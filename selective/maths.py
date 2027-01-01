"""The formulas of Selective-steering.md as code, each checked in tests/test_selective.py. Everything in float64, on the device of its input.

gate         ridge detector g(h) = w'h + b whose score no displacement in span(B) can change (B'w = 0)
Address      reads WHICH value a state holds (z, sums to 1, one-hot on the anchors) and moves it, keeping the rest of the state
commitment   how much of the ending a prefix has already decided, from k successes among n independent futures
tilt         the best reweighting of a decision at a fixed KL;  cancel: several writes whose side effects undo each other;  repair: the least change of an update that must not lower a forecast"""
import torch

D = torch.float64


def basis(*V, tol=1e-9):
    """orthonormal basis of the span of the columns of all V [width, any]"""
    u, s, _ = torch.linalg.svd(torch.cat([v.to(D).reshape(len(v), -1) for v in V], 1), full_matrices=False); return u[:, s > s.max() * tol]


def moves(edit):
    """all that an affine edit of shapes/fields.py can add to a state"""
    return basis(edit.U, edit.rest[:, None]) if float(edit.rest.norm()) > 0 else basis(edit.U)


def gate(x, y, B=None, reg=1e-2, scale=None):
    """min |y - xw - b|^2 + r |w|^2 subject to B'w = 0. r = reg * mean squared length of a (centred, projected) row, or reg * scale"""
    x, y = x.to(D), y.to(D); mu, m = x.mean(0), y.mean(); off = (lambda z: z) if B is None else (lambda z: z - (z @ B) @ B.T); X = off(x - mu); K = X @ X.T; r = max(reg * float(K.diagonal().mean() if scale is None else scale), 1e-12)
    w = off(X.T @ torch.linalg.solve(K + r * torch.eye(len(x), dtype=D, device=x.device), y - m)); return w, m - mu @ w


def corrected(x, y, B, r):
    """the same detector by the correction formula: w0 - K^-1 B (B'K^-1 B)^-1 B'w0"""
    X = x.to(D) - x.to(D).mean(0); K = X.T @ X + r * torch.eye(x.shape[1], dtype=D, device=x.device); w0 = torch.linalg.solve(K, X.T @ (y.to(D) - y.to(D).mean())); J = torch.linalg.solve(K, B); return w0 - J @ torch.linalg.solve(B.T @ J, B.T @ w0)


class Address:
    """M [width, values]: mean state of each value; C: within-value covariance (None: plain length). z(h) = 1/v + Q R (h - c), R the least noisy left inverse of the contrasts. at: the places of the values on their line (0, 1, 2 ... if not said; a gap where a value is missing); period: on a ring"""
    def __init__(self, M, C=None, ridge=1e-2, at=None, period=None):
        self.M = M = M.to(D); d, v = M.shape; self.v = v; self.period = period; self.at = torch.arange(v, dtype=D, device=M.device) if at is None else torch.as_tensor(at, dtype=D, device=M.device); self.c = M.mean(1); self.Q = torch.linalg.svd(torch.eye(v, dtype=D, device=M.device) - 1 / v)[0][:, :v - 1]; B = M @ self.Q
        if C is None: W = B
        else: C = C.to(D); W = torch.linalg.solve(C + ridge * C.trace() / d * torch.eye(d, dtype=D, device=M.device), B)
        self.R = torch.linalg.solve(B.T @ W, W.T)

    def z(self, h): return 1 / self.v + (h.to(D) - self.c) @ self.R.T @ self.Q.T

    def permute(self, h, p):
        """value i becomes value p[i]"""
        return (h.to(D) + self.z(h) @ (self.M[:, p] - self.M).T).to(h)

    def place(self, h):
        z = self.z(h)
        if not self.period: return z @ self.at
        t = self.at * 2 * torch.pi / self.period; return torch.atan2(z @ t.sin(), z @ t.cos()) * self.period / (2 * torch.pi) % self.period

    def curve(self, s):
        """the polygon through the anchors: closed on a ring, straight on beyond the ends of a line"""
        at, M = self.at, self.M.T
        if self.period: s = (s - at[0]) % self.period + at[0]; at, M = torch.cat([at, at[:1] + self.period]), torch.cat([M, M[:1]])
        i = (torch.searchsorted(at, s.contiguous(), right=True) - 1).clamp(0, len(at) - 2); t = ((s - at[i]) / (at[i + 1] - at[i]))[:, None]; return (1 - t) * M[i] + t * M[i + 1]

    def transport(self, h, f):
        s = self.place(h); return (h.to(D) + self.curve(f(s)) - self.curve(s)).to(h)


def commitment(k, n):
    """k [prefixes] successes among n futures each -> (base rate, chance that a second future succeeds given that the first did)"""
    k = torch.as_tensor(k, dtype=D); p = k.mean() / n; return float(p), float((k * (k - 1)).mean() / (n * (n - 1)) / p) if p > 0 else float("nan")


def tilt(p, V, eps):
    """argmax E_q V subject to KL(q || p) <= eps -> q"""
    lo, hi = 0., 1e6; q = p
    for _ in range(200):
        b = (lo + hi) / 2; q = (p.log() + b * (V - V.max())).softmax(-1); kl = float((q * (q / p).clamp_min(1e-300).log()).sum()); lo, hi = (b, hi) if kl < eps else (lo, b)
    return q


def cancel(a, C, m, lam=1e-6):
    """min |Cx|^2 + lam |x|^2 subject to a'x = m"""
    y = torch.linalg.solve(C.T @ C + lam * torch.eye(len(a), dtype=D, device=a.device), a); return m * y / (a @ y)


def repair(r, g): return r - (g @ r).clamp(max=0) * g / (g @ g)


def isometry(G, R):
    """G^-1/2 R G^1/2: keeps every distance measured by G"""
    w, V = torch.linalg.eigh(G); return (V * w ** -.5) @ V.T @ R @ (V * w ** .5) @ V.T


def free(a, b, rank):
    """the affine fit of shapes/fields.py without the rule that it has to be a rotation: it may reflect, as one step on an even ring does"""
    from shapes.fields import fit
    return fit(a, b, "free", rank)


def times(e, n):
    """an affine edit run n times, or backwards: h -> h'"""
    Gi = torch.linalg.inv(e.G) if n < 0 else None

    def f(h):
        x = h.to(D)
        for _ in range(abs(n)):
            if n > 0: z = x @ e.U; x = x + (e.my + (z - e.mx) @ e.G.T - z) @ e.U.T + e.rest
            else: z = (x - e.rest) @ e.U; x = x - e.rest + (e.mx + (z - e.my) @ Gi.T - z) @ e.U.T
        return x.to(h)
    return f
