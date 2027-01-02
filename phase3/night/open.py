"""Which stories are open? What can be read from the unedited model before any edit, held against the swing each story shows under each edit. Everything across families.
    python -m phase3.night.open MODEL PLAIN RUN      PLAIN: unedited texts of the same stories (n4p), RUN: the edits (n4)   -> results/.../RUN_open.json"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
from shapes.record import HERE
from phase2.emotion import short


def main(model, plain, run):
    D, T = f"{HERE}/results/phase3/{short(model)}/night/", f"{HERE}/data/phase3/{short(model)}/night/"; P, G = np.load(D + plain + "_read.npz")["none|"][:, :, 0], np.load(D + run + "_read.npz"); R = json.load(open(T + run + ".json"))["rows"]; Q = json.load(open(T + plain + ".json"))["rows"]; assert [(r["a"], r["k"], r["well"]) for r in R] == [(r["a"], r["k"], r["well"]) for r in Q]; k = np.array([r["k"] for r in R]); lv = np.nanmean(P, 1); X = {"spread of its own texts": np.nanstd(P, 1, ddof=1), "range of its own texts": np.nanmax(P, 1) - np.nanmin(P, 1), "level near the middle": -abs(lv - 4.5), "texts that say nothing of a feeling": np.isnan(P).mean(1)}; arms = [a for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+"))]; S = {a: np.nanmean(G[a + "|+"][:, :, 0], 1) - np.nanmean(G[a + "|-"][:, :, 0], 1) for a in arms}; O = {}
    ed = [a for a in arms if a != "visible" and a != "exact transplant"]; M = np.array([S[a] for a in ed]); ok = ~np.isnan(M).any(0); O["likeness of the swings over stories"] = {a: {b: round(float(np.corrcoef(S[a][ok], S[b][ok])[0, 1]), 2) for b in arms} for a in arms}; [print(f"{a:34s}", list(v.values())) for a, v in O["likeness of the swings over stories"].items()]; av = (M / np.nanstd(M, 1, keepdims=True)).mean(0)
    for n, x in {**X, "swing of the open motive": S.get("visible")}.items():
        if x is None: continue
        o = ok & ~np.isnan(x); O[n] = dict(mean_over_edits=round(float(spearmanr(x[o], av[o])[0]), 2), **{a: round(float(spearmanr(x[o], S[a][o])[0]), 2) for a in arms}); print(f"{n:38s}", O[n], flush=True)
    json.dump(O, open(D + run + "_open.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
