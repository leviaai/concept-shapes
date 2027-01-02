"""Every concept's sentence against every concept's question: swing (+ minus -) in points and in units of the spread inside a story; facts against the unedited texts.
    python -m phase4.matrix MODEL NAME BASE      BASE: the run with the unedited texts of the same stories"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot


def main(model, name, base):
    D = f"{HERE}/results/phase4/{short(model)}/"; C, G = np.load(D + name + "_concepts.npz"), np.load(D + name + "_read.npz"); z, zc = np.load(D + base + "_read.npz")["none|"], np.load(D + base + "_concepts.npz")["none|"]; R = json.load(open(f"{HERE}/data/phase4/{short(model)}/{name}.json"))["rows"]; e = np.array([r["k"] for r in R]); Q = [str(q) for q in C["questions"]]; sd = np.sqrt(np.nanmean(np.nanvar(zc, 1, ddof=1), 0)); O = dict(questions=Q, spread=sd.round(2).tolist()); print("questions", Q, "spread inside a story", sd.round(2))
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+")):
        d = np.nanmean(C[a + "|+"], 1) - np.nanmean(C[a + "|-"], 1); f = 50 * ((G[a + "|+"][:, :, 2] == 0).mean(1) + (G[a + "|-"][:, :, 2] == 0).mean(1)) - 100 * (z[:, :, 2] == 0).mean(1); h = np.nanmean(G[a + "|+"][:, :, 0], 1) - np.nanmean(G[a + "|-"][:, :, 0], 1); O[a] = dict(points={q: boot(lambda i: np.nanmean(d[i, c]), e, 1000)[:3] for c, q in enumerate(Q)}, happy=boot(lambda i: np.nanmean(h[i]), e, 1000)[:3], facts=boot(lambda i: f[i].mean(), e, 1000)[:3]); own = a.split(",")[0]; c = Q.index(own)
        print(f"{a:36s} own {O[a]['points'][own]} = {O[a]['points'][own][0] / sd[c]:.1f} spreads | others " + " ".join(f"{q} {O[a]['points'][q][0]:+.2f}" for q in Q if q != own) + f" happy {O[a]['happy'][0]:+.2f} | facts {O[a]['facts']}", flush=True)
    json.dump(O, open(D + name + "_matrix.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
