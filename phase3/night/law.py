"""The speed limit: for a small edit, |movement of E[f]| <= sd(f) sqrt(2 KL), with equality only for the pure reweighting by f. efficiency = movement / (sd(f) sqrt(2 nats)) = correlation between f and the slope of the log-chance along the edit.
    python -m phase3.night.law MODEL NAME"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events


def main(model, name):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G, N = np.load(D + "_read.npz"), np.load(D + "_nats.npz"); R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; e = np.array([r["k"] for r in R]); n = G["none|"][:, :, 0]; z = np.nanmean(n, 1); S = n.shape[1]; v = np.nanvar(n, 1, ddof=1); O = {}
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+")):
        r = {}
        for s, w in (("+", 1), ("-", -1)): x = np.nanmean(G[f"{a}|{s}"][:, :, 0], 1); k = N[f"{a}|{s}"].astype(float).sum(2).mean(1); f = lambda i: w * np.nanmean(x[i] - z[i]) / np.sqrt(np.nanmean(v[i]) * 2 * k[i].mean()); r[s] = dict(moved=round(float(w * np.nanmean(x - z)), 2), nats=round(float(k.mean()), 2), efficiency=over_events(f, e))
        O[a] = r; print(f"{a:34s}", "up", r["+"]["moved"], "for", r["+"]["nats"], "nats, efficiency", r["+"]["efficiency"], "| down", r["-"]["moved"], "for", r["-"]["nats"], "nats, efficiency", r["-"]["efficiency"], flush=True)
    json.dump(O, open(D + "_law.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
