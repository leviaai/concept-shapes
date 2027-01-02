"""Examples side by side, chosen by rank and not by hand: the stories at given quantiles of the swing of one arm.
    python -m phase3.night.show MODEL NAME ARM "ARM;ARM;.." [quantiles] [chars]      prints only; texts stay out of the repository"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short


def main(model, name, arm, others, qs=".02,.1,.5,.9,.98", chars=420):
    G = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_read.npz"); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; m = lambda a: np.nanmean(G[a][:, :, 0], 1); s = m(f"{arm}|+") - m(f"{arm}|-"); o = np.argsort(np.where(np.isnan(s), 1e9, s)); n = int((~np.isnan(s)).sum())
    for q in map(float, qs.split(",")):
        i = int(o[min(n - 1, int(q * n))]); r = R[i]; print(f"\n=== quantile {q}: story {i}, family {r['k']} | {r['fact'][0]} {'yes' if r['well'] else 'no'} | swing {s[i]:+.2f}")
        for a in ["none|"] + [f"{a}|{z}" for a in others.split(";") for z in "+-"]:
            if a not in X: continue
            v = G[a][i, :, 0]; j = int(np.nanargmin(abs(v - np.nanmedian(v)))) if np.isfinite(v).any() else 0; f = {0: "right", 1: "WRONG", 2: "left out"}[int(G[a][i, j, 2])]; print(f"  [{a:30s}] feeling {v[j]:.1f} (mean {np.nanmean(v):.1f}), fact {f}: {X[a][i][j][:int(chars)]}".replace("\n", " "))


if __name__ == "__main__": main(*sys.argv[1:])
