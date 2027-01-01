"""The edit behind the idea detector, judged by what the model then WRITES and by another reader, not by its own rating.
    python -m shapes.idea_free MODEL           -> results/free_texts_<model>.json (the texts)
    python -m shapes.idea_free judge MODEL     -> results/free_<model>.json, read by Mistral 5 Nano (QENano running)
    --held, with either                        -> free_texts_<model>-held.json, free_<model>-held.json: only `retell`, with stronger edits (x1.5, x2) and edits held over three layers

Sentences of the test part that only SHOW the idea (kind `idea`), rated 0 to 2 by Nano. The edit acts on the sentence inside the prompt, where the detector opens; what the model writes is not touched. Layer and strength as idea.py chose them (behind `idea`).
  retell     "Say the same in other words"           go on     "What happens next?": the changed idea has to carry on by itself
  low, high  the same without an edit, for the low sentences and for sentences rated 7 to 9: where it starts and where it should arrive
  neutral    sentences that say nothing about the concept: the texts must stay the same (share that is, letter for letter)
  judged     the concept 0 to 9 (NONE: says nothing), name kept, sound English 0 to 9"""
import functools, json, re, sys
import numpy as np, torch
from . import idea as I
from .idea import EVERY, Sentences, degree, lessons, run
from .record import HERE
from .steer import Lab

TASK = {"retell": "Say the same in other words, in one sentence.", "go on": "What happens next? Answer with two sentences."}; N = 40


@torch.inference_mode()
def write(lab, X, E=(), n=70, size=40):
    """E: [(layer, edit)], all at once"""
    out = []
    for at in range(0, len(X), size):
        B = X[at:at + size]; w = max(len(x[0]) for x in B); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); sel = torch.zeros(len(B), w, dtype=torch.bool)
        for j, (t, a, b) in enumerate(B): o = w - len(t); x[j, o:] = torch.tensor(t); m[j, o:] = 1; sel[j, o + a:o + b] = True
        sel = sel.cuda(); who = sel.nonzero()[:, 0] + at

        def hook(_, __, o, edit):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == w: h[sel] = edit(h[sel].float(), who).to(h.dtype)
            return o
        K = [lab.L[l].register_forward_hook(functools.partial(hook, edit=e)) for l, e in E]
        try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:]
        finally: [k.remove() for k in K]
        out += [t.strip() for t in lab.tok.batch_decode(y, skip_special_tokens=True)]
    return out


def main(model, held=False):
    from .quality import wiki
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in I.DEPTH}); name = model.split("/")[-1]; R = json.load(open(f"{HERE}/results/idea_{name}.json")); W = [t[:32] for t in wiki(lab.tok, 300, 200)]; O = {}
    for c in [c for c in R if "edit" in R[c] and "foreign" in R[c]]:
        S = Sentences(lab, c, W); M, tok = run(lab, S.X, grab=L, tokens=True); gi, gs, gt = lessons(S, M, L, {}, c)["all"]; axis = degree(S, M, L, {})["all"]; pos = S.at("fit", *EVERY); hi, lo = pos[S.rating[pos] >= 6.5], pos[S.rating[pos] <= 2.5]; C = {}

        def push(i, k): d = M[hi, i].mean(0) - M[lo, i].mean(0); return L[i], lambda h: h + k * d

        def place(i, a, p):
            """read how much of the concept is there, write what is missing (read and write fitted apart)"""
            if i not in C: z = torch.cat([tok[j][i][::4] for j in pos.tolist()]).cuda().double(); z = z - z.mean(0); cov = z.T @ z / len(z); cov = cov + .01 * cov.trace() / len(cov) * torch.eye(len(cov), device=0, dtype=cov.dtype); w = cov @ axis[i].W; C[i] = w / (axis[i].W @ w)
            f = axis[i]; w = C[i]; goal = f(M[:, i])[hi].mean(); return L[i], lambda h: h + ((a * 5. + p * (goal - f(h)))[:, None] * w).to(h)
        v, r = R[c]["edit"]["vector idea"], R[c]["edit"]["read+write idea"]; iv, ir, (a, p) = L.index(v["layer"]), L.index(r["layer"]), r["knob"]; E = {"vector": [push(iv, v["knob"])], "read+write": [place(ir, a, p)]}
        if held: E = {"vector x1.5": [push(iv, 1.5 * v["knob"])], "vector x2": [push(iv, 2 * v["knob"])], "vector held": [push(i, v["knob"] / 2) for i in (1, 2, 3)], "read+write held": [place(i, 1, 1) for i in (1, 2, 3)]}
        te = S.at("test", "idea"); pick = lambda t: t[torch.randperm(len(t), generator=torch.Generator().manual_seed(0))[:N].to(t.device)].tolist(); low, high, none = pick(te[S.rating[te] <= 2.5]), pick(te[S.rating[te] >= 6.5]), pick(S.at("test", "neutral")); o = gs(M[:, gi]) > gt; O[c] = dict(sentences={k: [S.D[j]["text"] for j in ix] for k, ix in (("low", low), ("high", high), ("neutral", none))}, names=[S.D[j]["name"] for j in low], opens={k: float(o[ix].double().mean()) for k, ix in (("low", low), ("neutral", none))}); print(c, O[c]["opens"], {k: [l for l, _ in e] for k, e in E.items()}, flush=True)
        for t, q in list(TASK.items())[:1 if held else 2]:
            X = lambda ix: [(S.X[j][0] + lab.enc("\n\n" + q + I.END), *S.X[j][1:]) for j in ix]; T = O[c][t] = dict(low=write(lab, X(low)), high=write(lab, X(high)), neutral=write(lab, X(none)))

            def behind(e, ix):
                g = o[ix]

                def z(h, who): m = g[who]; v = h.clone(); v[m] = e(h[m]); return v
                return z
            for k, e in E.items(): T[k], T[k + " neutral"] = (write(lab, X(ix), [(l, behind(f, ix)) for l, f in e]) for ix in (low, none)); print(f"  {t} {k}: neutral texts the same {np.mean([a == b for a, b in zip(T['neutral'], T[k + ' neutral'])]):.2f} | {O[c]['sentences']['low'][0]} -> {T['low'][0]} => {T[k][0]}", flush=True)
        json.dump(O, open(f"{HERE}/results/free_texts_{name}{"-held" if held else ""}.json", "w"), indent=1, ensure_ascii=False)


def judge(model, held=False):
    from concurrent.futures import ThreadPoolExecutor
    from .texts import ask, read
    name = model.split("/")[-1]; file = name + ("-held" if held else ""); T = json.load(open(f"{HERE}/results/free_texts_{file}.json")); O = {}; eng = lambda t: float(m[1]) if (m := re.search(r"RATING\s*=\s*(\d)", ask(f'A text:\n"{t}"\n\nIs this sound, natural English that makes sense? 0 = broken, 9 = flawless\nAnswer with exactly one line: RATING=digit', 20, 0.))) else float("nan"); known = json.load(open(f"{HERE}/results/free_{name}.json")) if held else {}
    with ThreadPoolExecutor(32) as e:
        for c, D in T.items():
            for t in [t for t in TASK if t in D]:
                R = O.setdefault(c, {})[t] = {k: known[c][t][k] for k in ("low", "high")} if held else {}; edits = [k for k in D[t] if k not in ("low", "high", "neutral") and not k.endswith(" neutral")]
                for k in ([] if held else ["low", "high"]) + edits:
                    x = list(e.map(lambda s: read(c, dict(text=s)), D[t][k])); v = np.array([float(a) for a in x if a is not None and a >= 0]); R[k] = dict(rating=float(v.mean()) if len(v) else float("nan"), says_nothing=float(np.mean([a == -1 for a in x])), english=float(np.nanmean(list(e.map(eng, D[t][k])))), name=float(np.mean([n.lower() in s.lower() for n, s in zip(D["names"], D[t][k])])) if k != "high" else None)
                low, high = R["low"]["rating"], R["high"]["rating"]
                for k in edits: R[k]["moved"] = (R[k]["rating"] - low) / (high - low); R[k]["neutral_same"] = float(np.mean([a == b for a, b in zip(D[t]["neutral"], D[t][k + " neutral"])]))
                print(f"{c:12s} {t:7s} low {low:.1f} high {high:.1f} | " + " | ".join(f"{k} {R[k]['rating']:.1f} (moved {R[k]['moved']:.0%}), name kept {R[k]['name']:.0%} (before {R['low']['name']:.0%}), English {R[k]['english']:.1f} (before {R['low']['english']:.1f}), neutral texts the same {R[k]['neutral_same']:.0%}" for k in edits), flush=True)
    json.dump(O, open(f"{HERE}/results/free_{file}.json", "w"), indent=1)


if __name__ == "__main__": a = [x for x in sys.argv[1:] if x != "--held"]; h = "--held" in sys.argv; judge(a[1], h) if a[0] == "judge" else main(a[0], h)
