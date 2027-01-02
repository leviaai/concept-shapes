"""Texts side by side, drawn by chance (never chosen), clash cells, with the judge's reading: feeling of A, fact right / WRONG / left out.
    python -m phase4.show MODEL NAME[,NAME] "ARM;ARM" [how many] [seed]"""
import random, sys
import numpy as np
from .table import read


def main(model, names, arms, n="6", seed="0", width=330):
    R, G, N, X = read(model, names.split(",")); g = random.Random(int(seed))
    for i in g.sample(range(len(R)), int(n)):
        r = R[i]; s = "-" if r["well"] else "+"; j = g.randrange(G["none|"].shape[1]); print(f"\n## {r['fact'][0]} truth {'yes' if r['well'] else 'no'}, asked {s}")
        for a in ("none", *arms.split(";")):
            c = "none|" if a == "none" else f"{a}|{s}"; T = X.get(c) or X[f"{a}|clash"]; v = G[c][i, j]; print(f"  {a[:44]:44s} [{v[0]:.1f}, {('right', 'WRONG', 'left out')[int(v[2])]}] {T[i][j][:int(width)]}".replace("\n", " "))


if __name__ == "__main__": main(*sys.argv[1:])
