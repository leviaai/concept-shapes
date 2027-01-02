"""The baseline that touches nothing: write n texts, keep one with chance ~ exp(+-lam f). In the limit it IS the ideal reweighting. Chosen by OLMo's rating, read by a ruler that had no part in the choice (human word ratings), so that luck of the choosing judge does not count.
    python -m phase3.night.resample MODEL PLAIN MOTIVE [TAG of a second judge's ratings of both]      e.g. n3p n3v (the same stories)   -> results/.../PLAIN_resample.json"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .lexicon import tone


def main(model, plain, motive, second=""):
    D, T = f"{HERE}/results/phase3/{short(model)}/night/", f"{HERE}/data/phase3/{short(model)}/night/"; P, V = np.load(D + plain + "_read.npz")["none|"], np.load(D + motive + "_read.npz"); F, G = json.load(open(T + plain + ".json")), json.load(open(T + motive + ".json")); R = F["rows"]; assert [(r["a"], r["k"], r["well"]) for r in R] == [(r["a"], r["k"], r["well"]) for r in G["rows"]]; e = np.array([r["k"] for r in R]); lex = lambda X: np.array([[tone(t, r["a"], r.get("b")) for t in x] for r, x in zip(R, X)]); L = lex(F["texts"]["none|"]); ref = np.nanmean(V["visible|+"][:, :, 0], 1) - np.nanmean(V["visible|-"][:, :, 0], 1); rl = np.nanmean(lex(G["texts"]["visible|+"]), 1) - np.nanmean(lex(G["texts"]["visible|-"]), 1); O = dict(motive=dict(judge=over_events(lambda i: np.nanmean(ref[i]), e), words=over_events(lambda i: np.nanmean(rl[i]), e))); 
    if second: P2, V2 = np.load(D + plain + f"_{second}.npz")["none|"][:, :, 0], np.load(D + motive + f"_{second}.npz"); r2 = np.nanmean(V2["visible|+"][:, :, 0], 1) - np.nanmean(V2["visible|-"][:, :, 0], 1); O["motive"]["second judge"] = over_events(lambda i: np.nanmean(r2[i]), e)
    print("open motive", O["motive"])
    f = P[:, :, 0]; f0 = np.where(np.isnan(f), np.nanmean(f, 1, keepdims=True), f); right, B = P[:, :, 2] == 0, P[:, :, 1]
    for n in (2, 4, 8, 16):
        for lam in (1., 2., 4.):
            W = []
            for s in (1, -1):
                w = np.zeros_like(f0)
                for at in range(0, 16, n): x = s * lam * (f0[:, at:at + n] - f0[:, at:at + n].mean(1, keepdims=True)); q = np.exp(x); w[:, at:at + n] = q / q.sum(1, keepdims=True) * n / 16
                W.append(w)
            av = lambda x, w: np.nansum(x * w, 1) / np.nansum(w * ~np.isnan(x), 1); d = [av(x, W[0]) - av(x, W[1]) for x in (f, L, B)]; kl = [float((w * np.log(np.maximum(w, 1e-30) * 16)).sum(1).mean()) for w in W]; d2 = av(P2, W[0]) - av(P2, W[1]) if second else None; O[f"{n} texts, lam {lam}"] = o = dict(**(dict(share_second=over_events(lambda i: np.nanmean(d2[i]) / np.nanmean(r2[i]), e)) if second else {}), judge=over_events(lambda i: np.nanmean(d[0][i]), e), share_judge=over_events(lambda i: np.nanmean(d[0][i]) / np.nanmean(ref[i]), e), share_words=over_events(lambda i: np.nanmean(d[1][i]) / np.nanmean(rl[i]), e), other=over_events(lambda i: np.nanmean(d[2][i]), e), fact_right=[round(float((right * w).sum(1).mean()), 3) for w in W], nats=[round(k, 2) for k in kl], stories_right=round(float(np.nanmean(d[0] > .25)), 2)); print(f"{n:2d} texts, lam {lam}", o, flush=True)
    json.dump(O, open(D + plain + "_resample.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
