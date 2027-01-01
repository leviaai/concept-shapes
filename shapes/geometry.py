"""What shape do the values of a concept lie on?

Most of what differs between "happy" and "sad" is which word it is, not where it stands on a scale. So the question is not how much of the
state a shape explains, but which COMPONENTS of the order are written in it. For the coordinate s of the values, orthogonal to each other:
    line  s | bend  s^2 without its part in s | ring  cos, sin of the angle (behind line and bend for a helix)
A straight line has `line` and no `bend`; an arc has both; a cyclic concept has `ring`.
Two measures, both from centroids of one half of the templates against the other half, so noise does not count:
    strength  variance along the component / variance along a random order of the same values. 1 = nothing. p: shuffled orders
    read      R2 of a ridge readout of the component for a value that it was not trained on. <= 0 = nothing. This is the strict one: a lookup table fails it
Only products between states are needed (gram), so the width of the model costs nothing."""
import numpy as np


def components(coord, period=None, cyclic=False, beside=()):
    """beside: other things known about the values (how rare a word is): what the order shares with them does not count for it"""
    s = np.asarray(coord, float); D = {}; Q = [np.ones_like(s) / len(s) ** .5]
    for c in beside:
        c = np.asarray(c, float)
        for q in Q: c = c - q * (q @ c)
        if np.linalg.norm(c) > 1e-6: Q.append(c / np.linalg.norm(c))

    def add(name, cols):
        out = []
        for c in cols:
            for q in Q + out: c = c - q * (q @ c)
            out.append(c / np.linalg.norm(c))
        D[name] = np.stack(out, 1); return out
    if not cyclic: Q += add("line", [s]); Q += add("bend", [((s - s.mean()) / s.std()) ** 2])
    if period: w = 2 * np.pi * s / period; add("ring", [np.cos(w), np.sin(w)])
    return D


def gram(X):
    """X [templates, values, width] -> products of all states, the mean of each template taken off"""
    import torch
    x = torch.as_tensor(np.asarray(X, np.float32)); x = (x.cuda() if torch.cuda.is_available() else x).double(); T, V, d = x.shape
    x = (x - x.mean(1, keepdim=True)).reshape(T * V, d); return (x @ x.T).cpu().numpy().reshape(T, V, T, V)


def halves(K, splits, rng):
    T = K.shape[0]; out = []
    for _ in range(splits):
        o = rng.permutation(T); a, b = o[:T // 2], o[T // 2:]; m = lambda i, j: K[i][:, :, j].mean((0, 2))
        aa, ab, bb = m(a, a), m(a, b), m(b, b); out += [(aa, ab), (bb, ab.T)]
    return out                                              # (train x train, train x test)


def readers(aa, ab, ridge=.1):
    """W[k]: the readout of the left-out value k is W[k] @ (component at the other values)"""
    V = len(aa); W = np.zeros((V, V))
    for k in range(V):
        i = np.flatnonzero(np.arange(V) != k); n = V - 1; K = aa[np.ix_(i, i)]; t = ab[i, k]; r = K.mean(0)
        Kc = K - r - r[:, None] + r.mean(); tc = t - t.mean() - r + r.mean(); a = np.linalg.solve(Kc + ridge * np.trace(Kc) / n * np.eye(n), tc)
        W[k, i] = a - a.mean() + 1 / n
    return W


def analyse(K, coord, period=None, cyclic=False, splits=10, shuffles=1000, seed=0, beside=()):
    rng = np.random.default_rng(seed); V = K.shape[1]; H = halves(K, splits, rng); G = sum((ab + ab.T) / 2 for _, ab in H) / len(H); W = [readers(*h) for h in H]
    base = np.full((V, V), 1 / (V - 1)); np.fill_diagonal(base, 0); G = G - G.mean(0) - G.mean(1)[:, None] + G.mean(); null = np.trace(G) / (V - 1); out = {}

    Ws = np.stack(W); coord = np.asarray(coord, float)

    def st(F): return (F * (G @ F)).sum((-1, -2)) / F.shape[-1] / null                      # F [..., values, columns]: many orders at once

    def read(F): return 1 - ((Ws[:, None] @ F - F) ** 2).sum((0, -1, -2)) / len(W) / ((base @ F - F) ** 2).sum((-1, -2))
    for n, F in components(coord, period, cyclic, beside).items():
        P = [rng.permutation(V) for _ in range(shuffles)]; s, r = float(st(F)), float(read(F[None])[0]); S = np.stack([components(coord[p], period, cyclic, beside)[n] for p in P]) if len(beside) else F[np.stack(P)]; m = min(shuffles, max(300, shuffles // 3))
        out[n] = dict(strength=s, share=s * F.shape[1] / (V - 1), read=r, p=float((1 + (st(S) >= s - 1e-12).sum()) / (1 + shuffles)), p_read=float((1 + (read(S[:m]) >= r - 1e-12).sum()) / (m + 1)))
    return out


def q_values(p):
    """Benjamini and Hochberg: the share of false finds among all that are at least as good as this one"""
    p = np.asarray(p, float); o = np.argsort(p); q = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]; out = np.empty(len(p)); out[o] = np.minimum(q, 1); return out
