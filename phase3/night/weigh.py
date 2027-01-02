"""The mean difference taken apart: what each layer, key or value, head, kind of token adds to the movement and to the cost, from the gradients of unedited texts alone; and the same block with one weight for every piece.
    python -m phase3.night.weigh MODEL OUT      -> results/.../OUT_weigh.json; adds "mean, weighed by ..." to OUT_directions.pt"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .directions import natural
from .geom import centred, load
from .score import ROLES, SPAN


def pieces(S, D, how, heads):
    """slope of every text along every piece of D [parts, kinds, width]: [texts, pieces], and the map from weights to a block"""
    P, R, W = D.shape; h = W // heads
    if how == "layer": return torch.einsum("nrpd,prd->np", S, D), lambda a: a[:, None, None] * D
    if how == "layer and kind": return torch.einsum("nrpd,prd->npr", S, D).flatten(1), lambda a: a.view(P, R, 1) * D
    return torch.einsum("nrphd,prhd->nph", S.view(len(S), R, P, heads, h), D.view(P, R, heads, h)).flatten(1), lambda a: (a.view(P, 1, heads, 1) * D.view(P, R, heads, h)).reshape(P, R, W)


def fit(X, f, lam, one):
    """weights around `one` (the plain mean at its best strength): ridge towards it"""
    A = X.T @ X; b = one @ X.T @ f / (one @ A @ one); r = f - X @ one * b; return one * b + torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(len(A), device=A.device), X.T @ r)


def main(model, out):
    Z = load(model, out); Z["S"] = Z["S"][:, [ROLES.index(r) for r in SPAN]]; P, _, _ = natural(model, out); D = P["mean"].cuda().float(); ix, story, k, f, S, _ = centred(Z); S, f, k = S.cuda(), f.cuda(), k.cuda(); heads = 4 if D.shape[2] == 512 else D.shape[2] // 128; c = lambda a, b: round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3); O = {}; F = f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt"; E = torch.load(F); n = len(f); L = D.shape[0] // 2
    X, _ = pieces(S, D, "layer", heads); mv = (X * f[:, None]).mean(0); tot = X.sum(1); O["efficiency of the whole"] = c(tot, f); O["keys alone"], O["values alone"] = c(X[:, 0::2].sum(1), f), c(X[:, 1::2].sum(1), f); O["part of the movement: keys"] = round(float(mv[0::2].sum() / mv.sum()), 2); O["layers alone"] = {f"{a} to {a + 3}": c(X[:, 2 * a:2 * a + 8].sum(1), f) for a in range(0, L, 4)}; O["part of the movement by layer"] = [round(float(x), 2) for x in (mv[0::2] + mv[1::2]) / mv.sum()]; O["part of the cost by layer (own square)"] = [round(float(x), 2) for x in ((X[:, 0::2] + X[:, 1::2]) ** 2).mean(0) / (tot ** 2).mean()]; kd = torch.einsum("nrpd,prd->nr", S, D); O["kinds alone"] = {r: c(kd[:, i], f) for i, r in enumerate(SPAN)}; O["movement by kind"] = {r: round(float((kd[:, i] * f).mean() / (tot * f).mean()), 2) for i, r in enumerate(SPAN)}
    for how in ("layer", "layer and kind", "head"):
        X, make = pieces(S, D, how, heads); one = torch.ones(X.shape[1], device=0); r = {}
        for lam in (.03, .3, 3., 30.):
            p = torch.zeros_like(f)
            for i in range(6): te = k % 6 == i; p[te] = X[te] @ fit(X[~te], f[~te], lam, one)
            r[lam] = c(p, f)
        best = max(r, key=r.get); a = fit(X, f, best, one); O[f"weighed by {how}"] = dict(held_out=r, weights_below_zero=round(float((a < 0).float().mean()), 2)); E[f"mean, weighed by {how}"] = dict(D=make(a).cpu())
        if how == "layer": O["weights by layer: keys"], O["weights by layer: values"] = ([round(float(x), 2) for x in a[j::2] / a.abs().max()] for j in (0, 1))
    [print(q, v) for q, v in O.items()]; torch.save(E, F); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_weigh.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
