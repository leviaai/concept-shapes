"""How much of a rating can ANY edit of the memory at A's words reach? Estimated as heritability is: f (texts within their stories) = <s, shared d> + <s, d of the family> + <s, d of the story> + rest, each d drawn at random in natural units. The parts of variance come from REML; nothing has to be foretold, so few texts a story are enough. sqrt(part) = highest efficiency of one edit for all / one a family / one a story.
    python -m phase3.night.herit MODEL OUT [sets]     processor only -> results/.../OUT_herit.json"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def contrasts(st):
    """orthonormal basis of what is left when every story has lost its mean: list of (texts, basis)"""
    O = []
    for s in np.unique(st): i = np.nonzero(st == s)[0]; n = len(i); q = np.linalg.qr(np.c_[np.ones(n), np.eye(n)[:, :n - 1]])[0][:, 1:]; O.append((i, q)) if n > 1 else None
    return O


def reml(y, Ks, it=60):
    """y: contrasts, Ks: kernels in contrasts (trace = size). Parts of variance >= 0, by EM steps and then average information. -> parts, standard errors, log-likelihood"""
    T = [torch.tensor(K, dtype=torch.float64) for K in Ks] + [torch.eye(len(y), dtype=torch.float64)]; y = torch.tensor(y, dtype=torch.float64); n = len(y); v = torch.full((len(T),), float(y @ y / n) / len(T), dtype=torch.float64); ll0 = -1e30
    def parts(v): V = sum(a * K for a, K in zip(v, T)); L = torch.linalg.cholesky(V); Vi = torch.cholesky_inverse(L); Py = Vi @ y; return Vi, Py, float(-L.diagonal().log().sum() - .5 * y @ Py)
    for t in range(it):
        Vi, Py, ll = parts(v); KP = [K @ Py for K in T]; g = torch.stack([-.5 * ((Vi * K).sum() - Py @ q) for K, q in zip(T, KP)]); AI = torch.stack([torch.stack([.5 * a @ (Vi @ b) for b in KP]) for a in KP])
        if t < 4: w = v + 2 * v ** 2 * g / n
        else:
            free = (v > 1e-7 * v.sum()) | (g > 0); d = torch.zeros_like(v); ix = torch.nonzero(free)[:, 0]; d[ix] = torch.linalg.solve(AI[ix][:, ix], g[ix]); s = 1.
            while True:
                w = (v + s * d).clamp(min=1e-9 * float(v.sum())); q = parts(w)[2] if w[-1] > 0 else -1e30
                if q >= ll - 1e-9 or s < 1e-3: break
                s /= 2
        if t > 5 and abs(ll - ll0) < 1e-5: break
        ll0, v = ll, w
    Vi, Py, ll = parts(v); KP = [K @ Py for K in T]; AI = torch.stack([torch.stack([.5 * a @ (Vi @ b) for b in KP]) for a in KP]); se = torch.linalg.pinv(AI).diagonal().clamp(min=0).sqrt(); return (v / v.sum()).numpy(), (se / v.sum()).numpy(), ll


def kernels(K, st, fam, C):
    """shared, family, story: the same inner products, cut to pairs of the same family or story"""
    def proj(A): return np.block([[q.T @ A[np.ix_(i, j)] @ p for j, p in C] for i, q in C])
    O = []
    for A in (K, K * (fam[:, None] == fam[None]), K * (st[:, None] == st[None])): B = proj(A); O.append(B / np.trace(B) * len(B))
    return O


def main(model, out, sets="values;keys;all entries;channel;layers 14-21, values"):
    from .directions import natural
    from .geom import centred, load
    from .score import SPAN
    torch.set_num_threads(24); Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]]; _, _, sc = natural(model, "n3"); ix, st, k, f, S, _ = centred(Z); st, k, f = st.numpy(), k.numpy(), f.double().numpy(); C = contrasts(st); y = np.concatenate([q.T @ f[i] for i, q in C]); O = {}; x = S * sc[:, 0][None, None]; del S; n, r, p, w = x.shape; cut = {"values": lambda: x[:, :, 1::2], "keys": lambda: x[:, :, 0::2], "all entries": lambda: x, "channel": lambda: torch.stack([x[:, :, 2 * l + 1, h * 128:(h + 1) * 128] for l, h in ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3))], 2), "layers 14-21, values": lambda: x[:, :, 29:44:2], "values, one for all kinds": lambda: x[:, :, 1::2].sum(1)}
    for s in sets.split(";"):
        X = cut[s]().reshape(n, -1).float(); K = (X @ X.T).double().numpy(); Ks = kernels(K, st, k, C); o = {}
        for name, use in (("one edit for all", [0]), ("one a story", [2]), ("all three", [0, 1, 2])):
            v, se, ll = reml(y, [Ks[j] for j in use]); o[name] = dict(part=np.round(v[:-1], 3).tolist(), se=np.round(se[:-1], 3).tolist(), ceiling=np.round(np.sqrt(np.cumsum(v[:-1])), 3).tolist(), loglik=round(ll, 1)); print(s, "|", name, o[name], flush=True)
        g = np.random.default_rng(0); yy = np.concatenate([g.permutation(q.T @ f[i]) for i, q in C]); v, se, _ = reml(yy, Ks); o["shuffled"] = dict(part=np.round(v[:-1], 3).tolist(), se=np.round(se[:-1], 3).tolist()); print(s, "| shuffled", o["shuffled"], flush=True); O[s] = o
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_herit.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
