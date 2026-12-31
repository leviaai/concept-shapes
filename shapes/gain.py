"""Where does an affine edit pay? Many scales, several sizes of model: the shape at the edited layer against what vector and affine map reach.
    python -m shapes.gain MODEL ...    -> results/gain_<model>.json;  python -m shapes.gain   the summary over all of them
For every scale (three values up, as in steer.py):
  bend     share of bend in line + bend (compare.py) at the layer where the edit is fitted;   agree   how alike the steps are: |mean step|^2 / mean |step|^2 of the centroids, noise taken off. 1 = one vector says it all
  at word  `clean` of the best vector and the best affine map, aimed at the word
  budget   the same with the edit always on, on every token, among settings that move ordinary text by less than 0.1 nats a token: precision at EQUAL, small damage
Both get a strength (the affine map: a part of its way). Settings are chosen on validation sentences, numbers are from the test."""
import json, os, sys
import numpy as np
import torch
from .fields import fit
from .geometry import components, gram
from .quality import forward, wiki
from .record import HERE
from .steer import TASK, TASK2, Bench, Lab, better

SCALES = [n for n in (*TASK, *TASK2) if n not in ("month", "weekday")]


def shape(B, l):
    x = B.H[:, :, l].float().cpu().numpy(); K = gram(x); T = len(x); F = components(B.c.coord); rng = np.random.default_rng(0); S, V = B.src, [B.nxt(v) for v in B.src]; P = np.zeros((len(S), B.V)); P[range(len(S)), S] = -1; P[range(len(S)), V] = 1; a, g = [], []
    for _ in range(20): o = rng.permutation(T); G = K[o[:T // 2]][:, :, o[T // 2:]].mean((0, 2)); G = (G + G.T) / 2; q = P @ G @ P.T; a.append(q.mean() / np.trace(q) * len(q)); G = G - G.mean(0) - G.mean(1)[:, None] + G.mean(); u, v = (np.trace(f.T @ G @ f) for f in F.values()); g.append(v / (u + v))
    return round(float(np.mean(g)), 3), round(float(np.mean(a)), 3)


def text_kl(lab, text, base, l, e):
    s = n = 0
    for (_, b, _), a in zip(forward(lab, text, l, e, last=False, batch=8), base): p = a.cuda().float(); q = b.log_softmax(-1); s += (p.exp() * (p - q)).sum(-1)[:, 1:].sum().item(); n += p.shape[0] * (p.shape[1] - 1)
    return s / n


def go(lab, name, text, base):
    B = Bench(lab, name, n_test=12); H, src, nxt = B.H, B.src, B.nxt; mid = B.layers[1]; b, a = shape(B, mid); R = dict(bend=b, agree=a, layer=mid)

    def make(kind, l, k):
        f = fit(H[:, src, l].flatten(0, 1), H[:, [nxt(v) for v in src], l].flatten(0, 1), kind, 1 if kind == "mean" else k[0]); w = k if kind == "mean" else k[1]; return lambda h, v=None: h + w * (f(h) - h)
    for kind, knobs in dict(mean=(.25, .5, 1, 2, 4, 8), affine=((4, 1), (11, 1), (4, .5), (11, .5), (4, .25), (11, .25))).items():
        T = [(B.judge("val", l, make(kind, l, k)), l, k) for l in B.layers[:3] for k in knobs]; v, l, k = max(T, key=better); r = B.judge("test", l, make(kind, l, k)); R[kind] = dict(clean=r["clean"], reach=r["reach"], wanted=r["wanted"], layer=l, knob=k)
        T = []
        for l in B.layers[:3]:
            for k in knobs:
                e = make(kind, l, k); c = text_kl(lab, text, base, l, e)
                if c < .1: T.append((B.judge("val", l, e, "all"), l, k, c))
        if T: v, l, k, c = max(T, key=better); r = B.judge("test", l, make(kind, l, k), "all"); R[kind + " budget"] = dict(clean=r["clean"], reach=r["reach"], layer=l, knob=k, text_kl=round(c, 4))
        else: R[kind + " budget"] = dict(clean=0., reach=0., none=True)
    print(f"{name:14s} bend {b:.2f} agree {a:.2f} wanted {R['mean']['wanted']:+.1f} | at word: vector {R['mean']['clean']:5.2f} affine {R['affine']['clean']:5.2f} | always on, damage < 0.1: vector {R['mean budget']['clean']:5.2f} affine {R['affine budget']['clean']:5.2f}", flush=True); return R


def summary():
    from scipy.stats import spearmanr
    A = []
    for m in ("0.5B", "1.5B", "3B", "7B", "14B"):
        f = f"{HERE}/results/gain_Qwen2.5-{m}-Instruct.json"
        if not os.path.exists(f): continue
        O = {n: r for n, r in json.load(open(f)).items() if abs(r["mean"]["wanted"]) >= 1.5}; g = {w: np.array([r["affine" + w]["clean"] - r["mean" + w]["clean"] for r in O.values()]) for w in ("", " budget")}; b, a = (np.array([r[k] for r in O.values()]) for k in ("bend", "agree")); A.append((m, b, a, g, list(O)))
        print(f"{m:5s} {len(O)} scales the model can rate | vector {np.mean([r['mean']['clean'] for r in O.values()]):.2f} affine {np.mean([r['affine']['clean'] for r in O.values()]):.2f} | equal damage: vector {np.mean([r['mean budget']['clean'] for r in O.values()]):.2f} affine {np.mean([r['affine budget']['clean'] for r in O.values()]):.2f}, affine ahead in {(g[' budget'] > 0).sum()} | gain against bend rho {spearmanr(b, g[''])[0]:+.2f} / {spearmanr(b, g[' budget'])[0]:+.2f}, against agree {spearmanr(a, g[''])[0]:+.2f} / {spearmanr(a, g[' budget'])[0]:+.2f}")
    if len(A) > 1:                                          # the same scale in two sizes: where the shape moved, did the gain?
        for i, j in ((0, -1), (1, -1)):
            if A[i][0] != A[j][0]:
                n = [x for x in A[i][4] if x in A[j][4]]; p, q = ([A[k][4].index(x) for x in n] for k in (i, j)); d = lambda t, w=None: (A[j][t][w] if w is not None else A[j][t])[q] - (A[i][t][w] if w is not None else A[i][t])[p]; print(f"{A[i][0]} -> {A[j][0]}, {len(n)} scales: change of gain against change of bend rho {spearmanr(d(1), d(3, ''))[0]:+.2f} / {spearmanr(d(1), d(3, ' budget'))[0]:+.2f}, of agree {spearmanr(d(2), d(3, ''))[0]:+.2f} / {spearmanr(d(2), d(3, ' budget'))[0]:+.2f}")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        lab = Lab(m); text = wiki(lab.tok, 16, 0); base = [a.log_softmax(-1).half().cpu() for _, a, _ in forward(lab, text, last=False, batch=8)]; O = {}; print(m)
        for n in (["happiness", "quality", "politeness", "politeness 2", "importance", "importance 2", "certainty", "danger", "anger", "size"] if "14B" in m else SCALES): O[n] = go(lab, n, text, base); json.dump(O, open(f"{HERE}/results/gain_{m.split('/')[-1]}.json", "w"), indent=1)
        del lab, base; torch.cuda.empty_cache()
    summary()
