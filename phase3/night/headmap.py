"""Which head carries which rating? For every key-value head and every rating: regression inside its 128 dimensions (the same vector for all tokens of A's stretch), families left out. And whether the directions of different ratings in the best head differ.
    python -m phase3.night.headmap MODEL OUT RUN      -> results/.../OUT_headmap.json, data/.../OUT_headmap.pt"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .geom import load
from .score import ROLES, SPAN


def main(model, out, run, lam=10.):
    torch.set_num_threads(48); lam = float(lam); Dr = f"{HERE}/results/phase3/{short(model)}/night/"; Z = load(model, out); C, G = np.load(Dr + run + "_concepts.npz"), np.load(Dr + run + "_read.npz")["none|"]; Q = [str(q) for q in C["questions"]] + ["happy"]; J = Z["jobs"]; seen = {}; ix, pos = [], []
    for j, t in enumerate(J):
        if t["arm"] == "none|": seen[t["i"]] = seen.get(t["i"], -1) + 1; ix.append(j); pos.append((t["i"], seen[t["i"]]))
    V = np.array([[*C["none|"][i, q], G[i, q, 0]] for i, q in pos]); ok = ~np.isnan(V).any(1); V, ix = V[ok], [j for j, o in zip(ix, ok) if o]; st = torch.tensor([J[j]["i"] for j in ix]); k = torch.tensor([Z["rows"][int(i)]["k"] for i in st]); n = torch.zeros(len(Z["rows"])).index_add_(0, st, torch.ones(len(st))).clamp(min=1)
    around = lambda x: x - (torch.zeros(len(n), x.shape[1]).index_add_(0, st, x) / n[:, None])[st]; V = around(torch.tensor(V).float()); rest = V.clone()
    for c in range(len(Q)): o = [q for q in range(len(Q)) if q != c]; rest[:, c] = V[:, c] - V[:, o] @ torch.linalg.lstsq(V[:, o], V[:, c:c + 1]).solution[:, 0]
    F = torch.cat([V, rest], 1); S = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float().sum(1)[ix]; P, W = S.shape[1:]; h = 4 if W == 512 else W // 128; w = W // h; A = np.zeros((P, h, F.shape[1])); B = torch.zeros(P, h, w, F.shape[1])
    for p in range(P):
        X = around(S[:, p]).view(len(st), h, w)
        for a in range(h):
            x = X[:, a]; y = torch.zeros_like(F); M = x.T @ x; c = x.T @ F; r = lam * M.diagonal().mean() * torch.eye(w)
            for i in range(6): te = k % 6 == i; y[te] = x[te] @ torch.linalg.solve(M - x[te].T @ x[te] + r, c - x[te].T @ F[te])
            A[p, a] = [float(torch.corrcoef(torch.stack([y[:, q], F[:, q]]))[0, 1]) for q in range(F.shape[1])]; B[p, a] = torch.linalg.solve(M + r, c)
    N = [*Q, *(q + ", rest held" for q in Q)]; O = {}; name = lambda p, a: f"{'kv'[p % 2]}{p // 2}.{a}"
    for q, t in enumerate(N): o = np.argsort(-np.nan_to_num(A[:, :, q], nan=-1).ravel())[:6]; O[t] = {name(*divmod(int(i), h)): round(float(A[:, :, q].ravel()[i]), 3) for i in o}; print(f"{t:24s}", O[t], flush=True)
    b = B[37, 1] if P == 56 else B.flatten(0, 1)[int(np.nanargmax(A[:, :, len(Q) - 1]))]; u = torch.nn.functional.normalize(b, dim=0); O["cosines in the best head"] = (u.T @ u).numpy().round(2).tolist(); print("cosines of the ratings' directions in v18.1", N[:len(Q)]); print((u.T @ u)[:len(Q), :len(Q)].numpy().round(2)); torch.save(dict(A=A, B=B, names=N), f"{HERE}/data/phase3/{short(model)}/night/{out}_headmap.pt"); json.dump(O, open(Dr + out + "_headmap.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
