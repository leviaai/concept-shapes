"""How few heads are enough? Forward choice of key-value heads of the mean difference (every head one weight, all kinds of tokens), chosen and weighed on the training families of each fold, tested on the others. Runs on the processor.
    python -m phase3.night.few MODEL OUT [BASE]      -> results/.../OUT_few.json; adds "mean, N heads" to OUT_directions.pt"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .geom import centred, load
from .score import ROLES, SPAN


def choose(X, f, m, lam=.01):
    """greedy: heads added one by one by what they explain, weights refitted with a small ridge. -> order, weights after every step"""
    A = X.T @ X; c = X.T @ f; d = lam * A.diagonal().mean(); take, W = [], []
    pool = range(X.shape[1]) if X.shape[1] <= 300 else torch.argsort(-(c ** 2 / A.diagonal().clamp(min=1e-12)))[:200].tolist()          # many heads: the 200 that explain most by themselves
    for _ in range(m):
        best = (-1, None, None)
        for j in pool:
            if j in take or A[j, j] <= 0: continue
            t = take + [j]; a = torch.linalg.solve(A[t][:, t] + d * torch.eye(len(t), dtype=A.dtype), c[t]); g = float(a @ c[t]); best = max(best, (g, j, a), key=lambda z: z[0])
        take.append(best[1]); W.append(best[2])
    return take, W


def main(model, out, base="mean difference"):
    torch.set_num_threads(48); Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]]; ix, story, k, f, S, _ = centred(Z); F = f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt"; E = torch.load(F); D = E[base]["D"].float(); P, R, W = D.shape; h = 4 if W == 512 else W // 128; X = torch.cat([torch.einsum("nrhd,rhd->nh", S[:, :, p].reshape(len(S), R, h, -1), D[p].view(R, h, -1)) for p in range(P)], 1).double(); f = f.double(); c = lambda a: round(float(torch.corrcoef(torch.stack([a, f]))[0, 1]), 3); M = (1, 2, 3, 4, 6, 8, 12, 16, 24); pr = {m: torch.zeros_like(f) for m in M}; picks = []
    for i in range(6):
        te = k % 6 == i; t, a = choose(X[~te], f[~te], max(M)); picks.append(t[:6])
        for m in M: pr[m][te] = X[te][:, t[:m]] @ a[m - 1]
    name = lambda j: f"{'kv'[(j // h) % 2]}{j // h // 2}.{j % h}"; O = dict(all_as_it_is=c(X.sum(1)), held_out={m: c(pr[m]) for m in M}, first_picks_by_fold=[[name(j) for j in t] for t in picks], alone={name(j): c(X[:, j]) for j in np.argsort([-abs(c(X[:, j])) for j in range(X.shape[1])])[:12]}); t, a = choose(X, f, max(M)); O["picks"] = [name(j) for j in t]
    for m in (1, 4, 8, 16):
        w = torch.zeros(P * h); w[t[:m]] = a[m - 1].float(); E[f"mean, {m} heads"] = dict(D=(D.view(P, R, h, -1) * w.view(P, 1, h, 1)).reshape(P, R, W))
    [print(q, v) for q, v in O.items()]; E0 = torch.load(F); E0.update({q: v for q, v in E.items() if q.endswith(" heads")}); torch.save(E0, F); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_few.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
