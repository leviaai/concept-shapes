"""S5: do the edits move an idea that no word names? "Maria folded each page and left them in an empty mailbox."
    python -m selective.implied run MODEL       -> results/selective/<model>/implied.json, data/selective/<model>/implied_texts.json
    python -m selective.implied judge MODEL     -> the written texts read by OLMo-2-7B (degree, facts kept, English): results/selective/<model>/implied_written.json

Sentences of kind `idea` in texts/<concept>.jsonl: fit split for fitting, a quarter of its settings for choosing layer and strength, test split for the numbers. Asked for: three points more, or less, than the model itself says of the sentence (where the scale has room).
Edits on every token of the sentence, behind one block:
  named steps     the map of single steps learned on NAMED words (selective/maths.py `free`), run three times, its displacement times the strength
  named vector    mean displacement of three steps between named words
  implied vector  mean state of implied high sentences minus implied low ones, for three points
  implied, placed the sentence is read first (where between the mean states of low, middle and high does it stand?), then moved along that curve
  random          the implied vector's length, another direction
score: 1 - |answer - wanted| / 3, 0 = as if nothing was done. kept: the name and the city are still answered as before"""
import json, os, sys
import numpy as np, torch
from causal.halfway import Parts
from shapes.idea import ASK, END, HEAD, run
from shapes.record import HERE
from shapes.steer import Lab
from shapes.texts import WHAT
from .maths import Address, free, times

CONCEPTS = ("happiness", "temperature", "quality"); LAYERS = (3, 7, 11, 15, 19); BY = 3.; KINDS = {"named steps": (.5, 1, 2), "named vector": (1, 2, 4, 8), "implied vector": (.5, 1, 2, 4, 8), "implied, placed": (.5, 1, 2, 4, 8), "random": (1, 2, 4, 8)}; WRITE = {"again": "Say this again in your own words, in one sentence.", "next": "Write the next two sentences of this story."}; EACH = 40; short = lambda m: m.split("/")[-1]


def go(lab, c, texts):
    B = Parts(lab, c); E = lab.enc; D = [json.loads(l) for l in open(f"{HERE}/texts/{c}.jsonl")]; D = [d for d in D if d["kind"] == "idea" and d["rating"] is not None]; q = ASK[0].format(WHAT[c][3]); h0 = E(HEAD); X = [(h0 + t, len(h0), len(h0) + len(t)) for t in (E(d["text"]) for d in D)]; ask = lambda ix, s: [(X[i][0] + E("\n\n" + s + END), X[i][1], X[i][2]) for i in ix]; dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); rate = lambda lo: (lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1)
    sets = sorted({d["setting"] for d in D if d["split"] == "fit"}); hold = set(sets[::4]); part = {"fit": [i for i, d in enumerate(D) if d["split"] == "fit" and d["setting"] not in hold], "val": [i for i, d in enumerate(D) if d["split"] == "fit" and d["setting"] in hold], "test": [i for i, d in enumerate(D) if d["split"] == "test"]}
    Y = torch.tensor([float(d["rating"]) for d in D], device=0); M, _ = run(lab, X, grab=LAYERS); own = rate(run(lab, ask(range(len(D)), q))); names = {k: run(lab, ask(range(len(D)), ASK[k])).argmax(1) for k in (1, 2)}; g = torch.Generator(device=0).manual_seed(0); f = torch.tensor(part["fit"], device=0); S = {}
    for j, l in enumerate(LAYERS):
        H = B.H[:, :, l]; a = range(B.V - 1); e = free(H[:, list(a)].flatten(0, 1), H[:, [v + 1 for v in a]].flatten(0, 1), 11); m = M[:, j]; y = Y[f]; bins = [f[y <= 2], f[(y > 2) & (y < 7)], f[y >= 7]]; C = torch.stack([m[b].double().mean(0) for b in bins], 1); at = [float(Y[b].mean()) for b in bins]; r = torch.cat([m[b].double() - C[:, i] for i, b in enumerate(bins)]); A = Address(C, r.T @ r / len(r), ridge=.1, at=at); v = ((C[:, 2] - C[:, 0]) / (at[2] - at[0]) * BY).float(); z = torch.randn(v.shape, generator=g, device=0); place = A.place(m); nv = (H[:, 3:] - H[:, :-3]).mean((0, 1))
        S[l] = dict(e=e, nv=nv, v=v, rand=z / z.norm() * v.norm(), A=A, place=place, read_error=float((place - Y)[part["test"]].abs().mean()), read_r=float(np.corrcoef(place[part["test"]].cpu(), Y[part["test"]].cpu())[0, 1]))

    def edit(kind, l, k, way, ix):
        s = S[l]; ix = torch.tensor(ix, device=0)
        if kind == "named steps": t = times(s["e"], int(3 * way)); return lambda h, who: h + k * (t(h) - h)
        if kind == "implied, placed": p = s["place"][ix]; d = (s["A"].curve(p + BY * way) - s["A"].curve(p)).float() * k; return lambda h, who: h + d[who]
        d = k * way * {"named vector": s["nv"], "implied vector": s["v"], "random": s["rand"]}[kind]; return lambda h, who: h + d
    room = lambda p, way: [i for i in part[p] if 0 <= own[i] + BY * way <= 9]; score = lambda lo, ix, way: 1 - (rate(lo) - own[ix] - BY * way).abs() / BY; R = dict(n={f"{w:+d}": len(room("test", w)) for w in (1, -1)}, own_rating_against_the_label=float(np.corrcoef(own.cpu(), Y.cpu())[0, 1]), reader={f"layer {l}": dict(off_by=round(S[l]["read_error"], 2), r=round(S[l]["read_r"], 2)) for l in LAYERS}); print(c, R, flush=True)
    for kind, K in KINDS.items():
        for way in (1, -1):
            v = room("val", way); T = [(float(score(run(lab, ask(v, q), l, edit(kind, l, k, way, v)), v, way).mean()), l, k) for l in LAYERS for k in K]; _, l, k = max(T); t = room("test", way); e = edit(kind, l, k, way, t); lo = run(lab, ask(t, q), l, e); s = score(lo, t, way).cpu().numpy(); same = torch.stack([run(lab, ask(t, ASK[n]), l, e).argmax(1) == names[n][t] for n in (1, 2)]).all(0); b = np.array([s[x].mean() for x in np.random.default_rng(0).integers(0, len(s), (2000, len(s)))])
            R.setdefault(kind, {})[f"{way:+d}"] = dict(layer=l, strength=k, score=round(float(s.mean()), 3), lo=round(float(np.quantile(b, .025)), 3), hi=round(float(np.quantile(b, .975)), 3), moved=round(float((rate(lo) - own[t]).mean()), 2), kept=round(float(same.double().mean()), 3))
            w = t[:EACH]; e = edit(kind, l, k, way, w)
            for task, say in WRITE.items(): texts += [dict(concept=c, task=task, kind=kind, way=way, i=i, source_text=D[i]["text"], text=x) for i, x in zip(w, generate(lab, ask(w, say), l, e))]
        print(f"  {kind:16s}", " | ".join(f"{w}: L{x['layer']} x{x['strength']} score {x['score']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}] moved {x['moved']:+.2f} kept {x['kept']:.2f}" for w, x in R[kind].items()), flush=True)
    for way in (1, -1):
        w = room("test", way)[:EACH]
        for task, say in WRITE.items(): texts += [dict(concept=c, task=task, kind="none", way=way, i=i, source_text=D[i]["text"], text=x) for i, x in zip(w, generate(lab, ask(w, say)))]
    return R


@torch.inference_mode()
def generate(lab, X, layer=None, edit=None, n=60, size=64):
    """X: [(ids, first, last + 1 of what is edited)] or [(ids, [places that are edited])], greedy"""
    out = []
    for at in range(0, len(X), size):
        B = X[at:at + size]; B = [(q[0], list(range(q[1], q[2])) if len(q) == 3 else q[1]) for q in B]; w = max(len(t) for t, _ in B); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); S = torch.zeros(len(B), w, dtype=torch.bool); H = None
        for j, (t, P) in enumerate(B): o = w - len(t); x[j, o:] = torch.tensor(t); m[j, o:] = 1; S[j, [o + p for p in P]] = True
        if edit:
            S = S.cuda(); who = S.nonzero()[:, 0] + at
            def f(_, __, o, S=S, who=who):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] == S.shape[1]: h[S] = edit(h[S].float(), who).to(h.dtype)
                return o
            H = lab.L[layer].register_forward_hook(f)
        try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)
        finally: H and H.remove()
        out += [t.strip() for t in lab.tok.batch_decode(y[:, w:], skip_special_tokens=True)]
    return out


def folder(model, kind): d = f"{HERE}/{kind}/selective/{short(model)}"; os.makedirs(d, exist_ok=True); return d


def main(model):
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); O, T = dict(model=model, asked_for="three points more or less than the model's own rating"), []
    for c in CONCEPTS: O[c] = go(lab, c, T); json.dump(O, open(f"{folder(model, 'results')}/implied.json", "w"), indent=1); json.dump(T, open(f"{folder(model, 'data')}/implied_texts.json", "w"), ensure_ascii=False)


def read(J, T, questions):
    """-> [texts, questions]: OLMo's mean digit"""
    from behave.olmo import ASK as Q
    say = lambda r, k: Q["degree"].format(t=r["text"], w=WHAT[r["concept"]][0], lo=WHAT[r["concept"]][1], hi=WHAT[r["concept"]][2]) if k == "degree" else Q[k].format(t=r["text"], s=r.get("source_text", "")); A = [[say(r, k) for k in questions] for r in T]; U = {}; [U.setdefault(q, len(U)) for a in A for q in a]; P = J.read(list(U)); m = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); return np.array([[m[U[q]] for q in a] for a in A])


def judge(model, J=None):
    from behave.olmo import Judge
    T = json.load(open(f"{folder(model, 'data')}/implied_texts.json")); V = read(J or Judge(), T, ("degree", "kept", "english")); base = {(r["concept"], r["task"], r["way"], r["i"]): v for r, v in zip(T, V) if r["kind"] == "none"}; O = dict(model=model, judge="OLMo-2-7B, mean digit", unit="points of 9, in the asked-for direction; asked for: 3 of the model's own points"); G = np.random.default_rng(0)
    for c in CONCEPTS:
        for task in WRITE:
            for kind in KINDS:
                for way in (1, -1):
                    d = np.array([v - base[c, task, way, r["i"]] for r, v in zip(T, V) if (r["concept"], r["task"], r["kind"], r["way"]) == (c, task, kind, way)]); m = d[:, 0] * way; b = m[G.integers(0, len(m), (2000, len(m)))].mean(1); O.setdefault(c, {}).setdefault(task, {}).setdefault(kind, {})[f"{way:+d}"] = dict(moved=round(float(m.mean()), 2), lo=round(float(np.quantile(b, .025)), 2), hi=round(float(np.quantile(b, .975)), 2), kept=round(float(d[:, 1].mean()), 2), english=round(float(d[:, 2].mean()), 2), n=len(d))
                x = O[c][task][kind]; print(f"{c:12s} {task:6s} {kind:16s} " + " | ".join(f"{w}: moved {y['moved']:+.2f} [{y['lo']:+.2f}, {y['hi']:+.2f}] kept {y['kept']:+.2f} English {y['english']:+.2f}" for w, y in x.items()), flush=True)
    json.dump(O, open(f"{folder(model, 'results')}/implied_written.json", "w"), indent=1)


if __name__ == "__main__": dict(run=main, judge=judge)[sys.argv[1]](sys.argv[2])
