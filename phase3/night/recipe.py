"""The edit from scratch for another model, without a rating and without a gradient: donors (the open motive, better and worse, 192 stories), the value heads in which donors of different families agree most, in each the mean donor in units of the donors' own size there.
    python -m phase3.night.recipe MODEL OUT [HEADS]      needs OUT_pairs.pt (python -m phase3.night.directions pairs MODEL OUT) -> entries "recipe, N heads" and "mean difference" in OUT_directions.pt"""
import json, os, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .byagree import agreement


def build(E, k, n, kinds):
    """E [donors, parts, kinds, width] -> block [parts, kinds, width], heads, agreement"""
    V = E[:, 1::2].mean(2); L = V.shape[1]; V = V.view(len(V), L, -1, 128).flatten(1, 2); per = V.shape[1] // L; a = agreement(V, k); a[:per] = -1; o = a.argsort(descending=True)[:n]; size = V.pow(2).sum(2).mean(0).sqrt(); D = torch.zeros(2 * L, kinds, per * 128)
    for j in map(int, o): D[2 * (j // per) + 1, :, j % per * 128:(j % per + 1) * 128] = V[:, j].mean(0) / size[j] * size[o].mean()
    return D, [f"v{int(j) // per}.{int(j) % per}" for j in o], a[o]


def main(model, out, heads="4,8,16"):
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; P = torch.load(F + "_pairs.pt"); E = P["each"].float(); k = np.array(P["k"]); T = torch.load(F + "_directions.pt") if os.path.exists(F + "_directions.pt") else {}; O = {}
    for n in map(int, heads.split(",")): D, h, a = build(E, k, n, E.shape[2]); T[f"recipe, {n} heads"] = dict(D=D); O[n] = h
    print("heads", O, "agreement", np.round(a.numpy(), 2).tolist()); T.setdefault("mean difference", dict(D=E.mean(0))); torch.save(T, F + "_directions.pt"); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_recipe.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
