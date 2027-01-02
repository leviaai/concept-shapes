"""Inside one value head: which kinds of tokens, and is the mean difference the best direction in its 128 dimensions? Slopes only, families left out.
    python -m phase3.night.onehead MODEL OUT LAYER HEAD"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .geom import centred, load
from .score import ROLES, SPAN


def main(model, out, l, h):
    l, h = int(l), int(h); torch.set_num_threads(32); Z = load(model, out); w = Z["S"].shape[-1] // 4 if Z["S"].shape[-1] == 512 else 128; p = 2 * l + 1; Z["S"] = Z["S"][:, :, p:p + 1, h * w:(h + 1) * w]; ix, st, k, f, S, _ = centred(Z); S = S[:, :, 0]; D = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt")["mean difference"]["D"].float()[p, :, h * w:(h + 1) * w]; sp = [ROLES.index(r) for r in SPAN]; c = lambda a: round(float(torch.corrcoef(torch.stack([a, f]))[0, 1]), 3); m = D.mean(0); O = dict(block=c(torch.einsum("nrd,rd->n", S[:, sp], D)), one_for_all_tokens=c(S[:, sp].sum(1) @ m)); O["by kind, its own difference"] = {r: c(S[:, ROLES.index(r)] @ D[i]) for i, r in enumerate(SPAN)}; O["by kind, the common difference"] = {r: c(S[:, i] @ m) for i, r in enumerate(ROLES)}; O["common difference on every token of the prompt"] = c(S.sum(1) @ m); O["common difference on the whole story"] = c(S[:, [ROLES.index(r) for r in ROLES if r not in ("head", "task", "end")]].sum(1) @ m)
    for n, X in (("regression in the head, five kinds", S[:, sp].flatten(1)), ("regression in the head, one for all", S[:, sp].sum(1)), ("regression in the head, all 14 kinds", S.flatten(1))):
        r = {}
        for lam in (.1, 1., 10., 100.):
            q = torch.zeros_like(f)
            for i in range(6): te = k % 6 == i; A = X[~te].T @ X[~te]; q[te] = X[te] @ torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(len(A)), X[~te].T @ f[~te])
            r[lam] = c(q)
        O[n] = r
    [print(q, v) for q, v in O.items()]; json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_head_{l}_{h}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
