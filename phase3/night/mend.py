"""Does the exact cost of a text (KL summed over its steps, known without any judge) tell which of the edited texts lost a fact? And what is left of swing and facts when of k edited texts the one with the SMALLEST cost is kept (no judge at run time)?
    python -m phase3.night.mend MODEL NAME[,NAME] [ARM;ARM]"""
import sys
import numpy as np
from .verdict import boot, pooled


def main(model, names, only=""):
    R, X, G, H, N = pooled(model, names.split(",")); e = np.array([r["k"] for r in R]); arms = [a for a in dict.fromkeys(c[:-2] for c in N if c.endswith("|+")) if f"{a}|-" in N and (not only or a in only.split(";"))]; rng = np.random.default_rng(0)
    for a in arms:
        n, f, v, o = [], [], {}, {}
        for s in "+-":
            z = N[f"{a}|{s}"]; g = G[f"{a}|{s}"][:, :z.shape[1]]; ok = (g[:, :, 2] == 0).astype(float); n.append((z - z.mean(1, keepdims=True)).ravel()); f.append((ok - ok.mean(1, keepdims=True)).ravel()); j = z.argmin(1); w = np.arange(len(z)); v[s] = (g[w, j, 0], g[w, j, 1], ok[w, j], z[w, j]); o[s] = (np.nanmean(g[:, :, 0], 1), np.nanmean(g[:, :, 1], 1), ok.mean(1), z.mean(1))
        sw = lambda q, c: q["+"][c] - q["-"][c]; fa = lambda q: (q["+"][2] + q["-"][2]) / 2; print(f"{a:38s} cost of a text with its fact right, inside a story r = {np.corrcoef(np.concatenate(n), np.concatenate(f))[0, 1]:+.2f} | all: swing {np.nanmean(sw(o, 0)):.2f} facts {fa(o).mean():.3f} nats {np.mean([o[s][3].mean() for s in '+-']):.1f} | least of {z.shape[1]}: swing {boot(lambda i: np.nanmean(sw(v, 0)[i]), e)[:3]} facts {fa(v).mean():.3f} gain {boot(lambda i: (fa(v) - fa(o))[i].mean(), e)[:3]} other {np.nanmean(sw(v, 1)):.2f} nats {np.mean([v[s][3].mean() for s in '+-']):.1f}", flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
