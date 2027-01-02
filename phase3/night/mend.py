"""Edit, then mend: texts written under the edit, weighed by  (P/Q)^a exp(+-lam f).  a = 1: unbiased for the ideal reweighting, whatever the edit did besides; a = 0: choosing among edited texts. Fewer texts are needed than without the edit, since the edit already leans the right way.
    python -m phase3.night.mend MODEL RUN      (RUN written with the log-ratio of every text)   -> results/.../RUN_mend.json"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .lexicon import tone


def main(model, run):
    D, T = f"{HERE}/results/phase3/{short(model)}/night/", f"{HERE}/data/phase3/{short(model)}/night/"; G, L = np.load(D + run + "_read.npz"), np.load(D + run + "_ratio.npz"); F = json.load(open(T + run + ".json")); R, X = F["rows"], F["texts"]; e = np.array([r["k"] for r in R]); lex = lambda a, n: np.array([[tone(t, r["a"], r.get("b")) for t in x[:n]] for r, x in zip(R, X[a])]); O = {}; rl = None
    if "visible|+" in X: n = len(X["visible|+"][0]); rl = np.nanmean(lex("visible|+", n), 1) - np.nanmean(lex("visible|-", n), 1)
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+") and not c.startswith("visible")):
        n = L[f"{a}|+"].shape[1]; V = {}
        for s, sg in (("+", 1), ("-", -1)): V[s] = (G[f"{a}|{s}"][:, :n, 0], lex(f"{a}|{s}", n), (G[f"{a}|{s}"][:, :n, 2] == 0).astype(float), L[f"{a}|{s}"], sg)
        for al in (0., .5, 1.):
            for lam in (0., 1., 2.):
                M = {}; es = []
                for s, (f, l, c, r, sg) in V.items():
                    g = np.where(np.isnan(f), np.nanmean(f, 1, keepdims=True), f); q = -al * r + sg * lam * np.nan_to_num(g - np.nanmean(g, 1, keepdims=True)); w = np.exp(q - q.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); av = lambda x: np.nansum(x * w, 1) / np.maximum(np.nansum(w * ~np.isnan(x), 1), 1e-9); M[s] = (av(f), av(l), av(c)); es.append((1 / (w ** 2).sum(1)).mean())
                d = [M["+"][j] - M["-"][j] for j in range(3)]; O[f"{a} | a {al} lam {lam}"] = o = dict(judge=over_events(lambda i: np.nanmean(d[0][i]), e), words=over_events(lambda i: np.nanmean(d[1][i]), e), fact_right=round(float(np.mean([M[s][2].mean() for s in "+-"])), 3), texts_that_count=round(float(np.mean(es)), 1), of=n)
                if rl is not None: o["share_words"] = over_events(lambda i: np.nanmean(d[1][i]) / np.nanmean(rl[i]), e)
                print(f"{a:36s} a {al} lam {lam}", o, flush=True)
    json.dump(O, open(D + run + "_mend.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
