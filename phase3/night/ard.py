"""Which heads? One variance for every head (values, one vector for all of A's words), all at once, by likelihood: heads that explain nothing go to zero by themselves. Then the edit is the posterior mean of d: a ridge with the ridge that each head deserves.
    python -m phase3.night.ard MODEL OUT [NAME]      -> entry NAME ("heads by likelihood") in OUT_directions.pt, results/.../OUT_ard.json. Needs about 2 GB of the card"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def project(x, st):
    """texts x anything -> contrasts inside stories (orthonormal), and the same for the ratings"""
    O = []
    for s in np.unique(st):
        i = np.nonzero(st == s)[0]; n = len(i)
        if n > 1: q = torch.tensor(np.linalg.qr(np.c_[np.ones(n), np.eye(n)[:, :n - 1]])[0][:, 1:], dtype=x.dtype); O.append(q.T @ x[i])
    return torch.cat(O)


def fit(X, y, it=300, tol=1e-3, w=128):
    """X [n, heads * w] in natural units, y [n]: variances of the heads and of the rest. v_j <- v_j sqrt(y'P K_j P y / tr(P K_j)), K_j = X_j X_j' without ever writing it down; every step raises the likelihood. Every second step goes further along the same way (as long as that helps)"""
    X, y = X.float(), y.double(); n, H = len(X), X.shape[1] // w; s = (X ** 2).view(n, H, w).sum((0, 2)) / n; X = X / s.repeat_interleave(w).sqrt(); v = torch.full((H + 1,), float(y @ y) / n / 2 / H, device=X.device); v[H] = float(y @ y) / n / 2
    def look(v):
        V = ((X * v[:H].repeat_interleave(w)) @ X.T).double(); V.diagonal().add_(float(v[H])); L = torch.linalg.cholesky(V); Py = torch.cholesky_solve(y[:, None], L)[:, 0]; return L, Py, float(-L.diagonal().log().sum() - .5 * y @ Py)
    L, Py, ll = look(v); jump = 1.
    for t in range(it):
        Vi = torch.cholesky_inverse(L); q = (X.T @ Py.float()).view(H, w).pow(2).sum(1); tr = ((Vi.float() @ X) * X).sum(0).view(H, w).sum(1); r = torch.cat([q / tr, (Py @ Py / Vi.diagonal().sum()).float()[None]]).clamp(min=1e-12).sqrt(); ll0 = ll; z = v * r ** jump; A = look(z)
        if A[2] < ll: jump = 1.; z = v * r; A = look(z)
        else: jump = min(jump * 1.3, 12.)
        v = z; L, Py, ll = A
        if t > 10 and ll - ll0 < tol: break
    d = v[:H].repeat_interleave(w) * (X.T @ Py.float()) / s.repeat_interleave(w).sqrt(); return v, d, ll, t


def main(model, out, name="heads by likelihood"):
    from .directions import natural
    from .geom import centred, load
    from .score import SPAN
    torch.set_num_threads(24); t0 = time.time(); R = f"{HERE}/results/phase3/{short(model)}/night/"; F = f"{HERE}/data/phase3/{short(model)}/night/"; Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]][:, :, 1::2].float().sum(1, keepdim=True); _, _, sc = natural(model, "n3"); sc = sc[1::2, 0]; _, st, k, f, S, _ = centred(Z); st, k = st.numpy(), k.numpy(); L = S.shape[2]; X = (S[:, 0] * sc[None]).view(len(S), L, -1, 128).flatten(1, 2); del S; H = X.shape[1]; per = H // L; c = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3); O = {}
    def solve(i):
        """variances from the texts i, and d in natural units"""
        Xc, y = project(X[i].flatten(1), st[i]), project(f[i][:, None].float(), st[i])[:, 0]; v, d, ll, t = fit(Xc.cuda(), y.cuda()); return v.cpu(), d.cpu().view(H, 128), ll, t
    fam = np.unique(k); g = np.random.default_rng(0); fo = {int(x): i % 6 for i, x in enumerate(g.permutation(fam))}; fold = np.array([fo[int(x)] for x in k]); P = np.zeros(len(f)); V = []
    for i in range(6): tr, te = np.nonzero(fold != i)[0], np.nonzero(fold == i)[0]; v, d, ll, t = solve(tr); P[te] = (X[te] * d[None]).sum((1, 2)).numpy(); V.append(v[:H] / v.sum()); print("fold", i, "steps", t, "loglik", round(ll, 1), "left out:", c(P[te], f[te].numpy()), round(time.time() - t0), "s", flush=True)
    V = torch.stack(V); O["held out"] = c(P, f.numpy()); v, d, ll, t = solve(np.arange(len(f))); part = v[:H] / v.sum(); o = part.argsort(descending=True); O |= dict(loglik=round(ll, 1), ceiling=round(float(part.sum() ** .5), 3), heads=[dict(head=f"v{int(j) // per}.{int(j) % per}", part=round(float(part[j]), 4), in_folds=int((V[:, j] > .002).sum())) for j in o[:20]], heads_above_a_thousandth=int((part > .001).sum())); print({a: b for a, b in O.items() if a != "heads"}); print([(h["head"], h["part"], h["in_folds"]) for h in O["heads"]], flush=True)
    w = X.shape[2]; D = torch.zeros(2 * L, len(SPAN), per * w); D[1::2] = (d.view(L, per * w) * sc)[:, None]; E = torch.load(F + "n3_directions.pt"); E[name] = dict(D=D); torch.save(E, F + "n3_directions.pt"); json.dump(O, open(R + out.replace("+", "_") + "_ard.json", "w"), indent=1); print("saved", name, round(time.time() - t0), "s")


if __name__ == "__main__": main(*sys.argv[1:])
