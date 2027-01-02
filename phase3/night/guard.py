"""An edit that moves A's feeling and, to first order, nothing else that is rated: what it would do to B's feeling and to the facts is read from the unedited texts and taken out.
    python -m phase3.night.guard MODEL "OUT:RUN;.." [save ENTRY NEW]     foretold leaks of every entry of n3_directions.pt, then the guarded fit (families left out)"""
import json, os, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .refit import HEADS, inside
from .score import SPAN


def gather(model, src):
    from .geom import load
    R0, F0 = f"{HERE}/results/phase3/{short(model)}/night/", f"{HERE}/data/phase3/{short(model)}/night/"; S, st, k, Y, n0 = [], [], [], {}, 0
    for s in src.split(";"):
        out, run = s.split(":"); Z = load(model, out); F = json.load(open(F0 + run + ".json")); rows, X = F["rows"], F["texts"]["none|"]; keep = [j for j, t in enumerate(Z["jobs"]) if t["arm"] == "none|" and t["i"] < len(rows)]; C, at = {}, []
        for j in keep: i = Z["jobs"][j]["i"]; c = C[i] = C.get(i, -1) + 1; at.append((i, c))
        at = np.array(at); S.append(Z["S"][keep][:, [Z["roles"].index(r) for r in SPAN]][:, :, 1::2].float().sum(1)); del Z; G = np.load(R0 + run + "_read.npz")["none|"][at[:, 0], at[:, 1]]; q2 = f"{R0}{run}_second.npz"; A = G[:, 0]
        if os.path.exists(q2): G2 = np.load(q2)["none|"][at[:, 0], at[:, 1]]; A2 = G2[:, 0]
        else: A2 = np.full(len(at), np.nan)
        [Y.setdefault(n, []).append(v) for n, v in dict(A=A, A2=A2, B=G[:, 1], fact=(G[:, 2] == 0).astype(float), length=np.array([len(X[i][c].split()) for i, c in at], float)).items()]; st.append(at[:, 0] + n0); k.append(np.array([rows[i]["k"] for i in at[:, 0]])); n0 += len(rows)
    S, st, k, Y = torch.cat(S), np.concatenate(st), np.concatenate(k), {n: np.concatenate(v) for n, v in Y.items()}; u, ix = np.unique(st, return_inverse=True); ix = torch.tensor(ix); m = torch.zeros(len(u), *S.shape[1:]).index_add_(0, ix, S) / torch.bincount(ix).view(-1, 1, 1); S -= m[ix]; Y = {n: inside(v, st) for n, v in Y.items() if not np.isnan(v).all()}
    if "A2" in Y: Y["A"] = Y["A"] + Y.pop("A2"); Y["A"] /= Y["A"].std()
    return S, st, k, Y


def main(model, src, save="", entry="", new=""):
    torch.set_num_threads(24); S, st, k, Y = gather(model, src); p = f"{HERE}/data/phase3/{short(model)}/night/n3_directions.pt"; E = torch.load(p); N = list(Y); C = np.corrcoef(np.stack([Y[n] for n in N])); O = dict(texts=len(k), ratings={a: dict(zip(N, C[i].round(2).tolist())) for i, a in enumerate(N)}); print("ratings inside stories", O["ratings"]); r = lambda q, n: round(float(np.corrcoef(q, Y[n])[0, 1]), 3)
    for n, e in E.items():
        if "D" in e and e["D"].shape[0] == 2 * S.shape[1] and float(e["D"][1::2].abs().sum()) > 0: q = torch.einsum("nlw,lw->n", S, e["D"].float()[1::2].mean(1)).numpy(); O[n] = {y: r(q, y) for y in N}; print(f"{n:38s}", O[n])
    fam = np.unique(k); g = np.random.default_rng(0); fo = {int(v): i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[int(v)] for v in k]); x = torch.cat([S[:, l, h * 128:(h + 1) * 128] for l, h in HEADS], 1).double().cuda(); sd = x.std(0); x = x / sd; out = [n for n in N if n not in ("A", "length")]; f = {n: torch.tensor(Y[n], device=0) for n in N}
    def fit(tr, lam, guard, base=None):
        """ridge for A in the channel, then minus the combination of the ridges for B and the facts that takes its covariance with them away (on the texts it was fitted to)"""
        a = x[tr]; M = a.T @ a; M = M + lam * M.diagonal().mean() * torch.eye(M.shape[0], device=0, dtype=M.dtype); w = {n: torch.linalg.solve(M, a.T @ f[n][tr]) for n in ["A", *out]}; d = w["A"] if base is None else base
        if guard: W = torch.stack([w[n] for n in out], 1); c = torch.stack([a.T @ f[n][tr] for n in out], 1); d = d - W @ torch.linalg.solve(c.T @ W, c.T @ d)
        return d
    b0 = None if not entry else torch.cat([E[entry]["D"].float()[2 * l + 1].mean(0)[h * 128:(h + 1) * 128] for l, h in HEADS]).double().cuda() * sd
    for how, base in (("fit", None), (entry, b0)):
        if how and (base is not None or how == "fit"):
            for guard in (False, True):
                for lam in (1., 3., 10.) if how == "fit" else (3.,):
                    P = np.zeros(len(k))
                    for i in range(6): te, tr = (torch.tensor(np.nonzero(q)[0], device=0) for q in (fold == i, fold != i)); P[fold == i] = (x[te] @ fit(tr, lam, guard, base)).cpu().numpy()
                    O[f"left out: {how}, ridge {lam}, guarded {guard}"] = o = {y: r(P, y) for y in N}; print(f"left out: {how}, ridge {lam}, guarded {guard}", o, flush=True)
    if save:
        d = (fit(torch.arange(len(k), device=0), 3., True, b0) / sd).float().cpu(); D = torch.zeros(2 * S.shape[1], len(SPAN), S.shape[2]); [D[2 * l + 1].__setitem__((slice(None), slice(h * 128, (h + 1) * 128)), d[i * 128:(i + 1) * 128]) for i, (l, h) in enumerate(HEADS)]; E[new] = dict(D=D); torch.save(E, p); print("saved", new)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/guard.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
