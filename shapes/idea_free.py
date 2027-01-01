"""The edit behind the idea detector, judged by what the model then WRITES and by another reader, not by its own rating.
    python -m shapes.idea_free MODEL           -> results/free_texts_<model>.json (the texts)
    python -m shapes.idea_free judge MODEL     -> results/free_<model>.json, read by Mistral 5 Nano (QENano running)

Sentences of the test part that only SHOW the idea (kind `idea`), rated 0 to 2 by Nano. The edit acts on the sentence inside the prompt, where the detector opens; what the model writes is not touched. Layer and strength as idea.py chose them (behind `idea`).
  retell     "Say the same in other words"           go on     "What happens next?": the changed idea has to carry on by itself
  low, high  the same without an edit, for the low sentences and for sentences rated 7 to 9: where it starts and where it should arrive
  neutral    sentences that say nothing about the concept: the texts must stay the same (share that is, letter for letter)
  judged     the concept 0 to 9 (NONE: says nothing), name kept, sound English 0 to 9"""
import json, re, sys
import numpy as np, torch
from . import idea as I
from .idea import EVERY, Sentences, degree, lessons, run
from .record import HERE
from .steer import Lab

TASK = {"retell": "Say the same in other words, in one sentence.", "go on": "What happens next? Answer with two sentences."}; N = 40


@torch.inference_mode()
def write(lab, X, layer=None, edit=None, n=70, size=40):
    out = []
    for at in range(0, len(X), size):
        B = X[at:at + size]; w = max(len(x[0]) for x in B); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); sel = torch.zeros(len(B), w, dtype=torch.bool)
        for j, (t, a, b) in enumerate(B): o = w - len(t); x[j, o:] = torch.tensor(t); m[j, o:] = 1; sel[j, o + a:o + b] = True
        sel = sel.cuda(); who = sel.nonzero()[:, 0] + at

        def hook(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == w: h[sel] = edit(h[sel].float(), who).to(h.dtype)
            return o
        k = lab.L[layer].register_forward_hook(hook) if edit else None
        try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:]
        finally: k and k.remove()
        out += [t.strip() for t in lab.tok.batch_decode(y, skip_special_tokens=True)]
    return out


def main(model):
    from .quality import wiki
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in I.DEPTH}); name = model.split("/")[-1]; R = json.load(open(f"{HERE}/results/idea_{name}.json")); W = [t[:32] for t in wiki(lab.tok, 300, 200)]; O = {}
    for c in [c for c in R if "edit" in R[c] and "foreign" in R[c]]:
        S = Sentences(lab, c, W); M, tok = run(lab, S.X, grab=L, tokens=True); gi, gs, gt = lessons(S, M, L, {}, c)["all"]; axis = degree(S, M, L, {})["all"]; pos = S.at("fit", *EVERY); hi, lo = pos[S.rating[pos] >= 6.5], pos[S.rating[pos] <= 2.5]; r = R[c]["edit"]["vector idea"]; l, k = r["layer"], r["knob"]; i = L.index(l); d = M[hi, i].mean(0) - M[lo, i].mean(0); E = {"vector": (l, lambda h, d=d, k=k: h + k * d)}
        r = R[c]["edit"]["read+write idea"]; l, (a, p) = r["layer"], r["knob"]; i = L.index(l); C = torch.cat([tok[j][i][::4] for j in pos.tolist()]).cuda().double(); C = C - C.mean(0); cov = C.T @ C / len(C); cov = cov + .01 * cov.trace() / len(cov) * torch.eye(len(cov), device=0, dtype=cov.dtype); s = axis[i]; w = cov @ s.W; w = w / (s.W @ w); goal = s(M[:, i])[hi].mean(); E["read+write"] = (l, lambda h, s=s, w=w, goal=goal, a=a, p=p: h + ((a * 5. + p * (goal - s(h)))[:, None] * w).to(h))
        te = S.at("test", "idea"); pick = lambda t: t[torch.randperm(len(t), generator=torch.Generator().manual_seed(0))[:N].to(t.device)].tolist(); low, high, none = pick(te[S.rating[te] <= 2.5]), pick(te[S.rating[te] >= 6.5]), pick(S.at("test", "neutral")); o = gs(M[:, gi]) > gt; O[c] = dict(sentences={k: [S.D[j]["text"] for j in ix] for k, ix in (("low", low), ("high", high), ("neutral", none))}, names=[S.D[j]["name"] for j in low], opens={k: float(o[ix].double().mean()) for k, ix in (("low", low), ("neutral", none))}); print(c, O[c]["opens"], {k: l for k, (l, _) in E.items()}, flush=True)
        for t, q in TASK.items():
            X = lambda ix: [(S.X[j][0] + lab.enc("\n\n" + q + I.END), *S.X[j][1:]) for j in ix]; T = O[c][t] = dict(low=write(lab, X(low)), high=write(lab, X(high)), neutral=write(lab, X(none)))

            def behind(e, ix):
                g = o[ix]

                def z(h, who): m = g[who]; v = h.clone(); v[m] = e(h[m]); return v
                return z
            for k, (l, e) in E.items(): T[k] = write(lab, X(low), l, behind(e, low)); T[k + " neutral"] = write(lab, X(none), l, behind(e, none)); print(f"  {t} {k}: neutral texts the same {np.mean([a == b for a, b in zip(T['neutral'], T[k + ' neutral'])]):.2f} | {O[c]['sentences']['low'][0]} -> {T['low'][0]} => {T[k][0]}", flush=True)
        json.dump(O, open(f"{HERE}/results/free_texts_{name}.json", "w"), indent=1, ensure_ascii=False)


def judge(model):
    from concurrent.futures import ThreadPoolExecutor
    from .texts import ask, read
    name = model.split("/")[-1]; T = json.load(open(f"{HERE}/results/free_texts_{name}.json")); O = {}; eng = lambda t: float(m[1]) if (m := re.search(r"RATING\s*=\s*(\d)", ask(f'A text:\n"{t}"\n\nIs this sound, natural English that makes sense? 0 = broken, 9 = flawless\nAnswer with exactly one line: RATING=digit', 20, 0.))) else float("nan")
    with ThreadPoolExecutor(32) as e:
        for c, D in T.items():
            for t in TASK:
                far = {}; R = O.setdefault(c, {})[t] = {}
                for k in ("low", "high", "vector", "read+write"):
                    x = list(e.map(lambda s: read(c, dict(text=s)), D[t][k])); v = np.array([float(a) for a in x if a is not None and a >= 0]); R[k] = dict(rating=float(v.mean()) if len(v) else float("nan"), says_nothing=float(np.mean([a == -1 for a in x])), english=float(np.nanmean(list(e.map(eng, D[t][k])))), name=float(np.mean([n.lower() in s.lower() for n, s in zip(D["names"], D[t][k])])) if k != "high" else None); far[k] = R[k]["rating"]
                for k in ("vector", "read+write"): R[k]["moved"] = (far[k] - far["low"]) / (far["high"] - far["low"]); R[k]["neutral_same"] = float(np.mean([a == b for a, b in zip(D[t]["neutral"], D[t][k + " neutral"])]))
                print(f"{c:12s} {t:7s} low {far['low']:.1f} high {far['high']:.1f} | " + " | ".join(f"{k} {far[k]:.1f} (moved {R[k]['moved']:.0%}), name kept {R[k]['name']:.0%} (before {R['low']['name']:.0%}), English {R[k]['english']:.1f} (before {R['low']['english']:.1f}), neutral texts the same {R[k]['neutral_same']:.0%}" for k in ("vector", "read+write")), flush=True)
    json.dump(O, open(f"{HERE}/results/free_{name}.json", "w"), indent=1)


if __name__ == "__main__": judge(sys.argv[2]) if sys.argv[1] == "judge" else main(sys.argv[1])
