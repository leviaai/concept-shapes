"""The small mathematics behind causal/. No model, no card: everything here is tested in tests/test_causal.py.

  swap as a mirror   trading the coordinates of two unit vectors u, v by a part a is h - 2 a d (d'h), d = (u - v) / |u - v|: the contrast is multiplied by 1 - 2 a.
                     a = 0.5 takes the contrast away, 1 is the exact swap, 16 multiplies it by -31
  flow               an affine step as a movement in time: T_t = exp(t log [G b; 0 1]) (Affine Concept Fields, arXiv 2612.33654, appendix C)
  least              the weakest mixture of pushes that does what is asked and leaves the protected answers alone
  bound              the least sequence KL that can take the chance of an event from p to q"""
import numpy as np
import scipy.linalg as sl
import torch


def mirror(u, v):
    """unit contrast of two lens directions"""
    d = u / u.norm() - v / v.norm(); return d / d.norm()


def set_to(h, d, mu, target, a=1.):
    """the coordinate along the unit vector d, counted from mu, moved the part a of the way to `target`; everything orthogonal to d stays"""
    return h + a * (target - (h - mu) @ d)[..., None] * d


def real_log(G, B=None, tol=1e-6):
    """principal logarithm of G. If G has eigenvalues on (-inf, 0] there is none: then the rotation between the whitened clouds is turned by a little less (B: root of the source's covariance), which keeps the target's covariance.
    -> log, the G it belongs to, the part of the rotation that was kept (1 = untouched)"""
    G = np.asarray(G, float); B = np.eye(len(G)) if B is None else np.asarray(B, float)

    def bad(M): e = np.linalg.eigvals(M); return bool(((np.abs(e.imag) < tol * np.abs(e).max()) & (e.real <= tol * np.abs(e).max())).any())
    part, M = 1., G
    if bad(G):
        H, Q = (lambda U, s, V: (U @ np.diag(s) @ U.T, U @ V))(*np.linalg.svd(np.linalg.solve(B, G @ B)))
        if np.linalg.det(Q) < 0: raise ValueError("a reflection: no rotation leads there")
        W = np.real(sl.logm(Q)) if not bad(Q) else half_turn(Q)
        for part in np.arange(.995, 0, -.005):
            M = B @ H @ sl.expm(part * W) @ np.linalg.inv(B)
            if not bad(M): break
    K = sl.logm(M)
    if np.abs(K.imag).max() > 1e-6 * max(1, np.abs(K.real).max()): raise ValueError("no real logarithm")
    return K.real, M, float(part)


def half_turn(Q):
    """a real skew logarithm of a rotation that has eigenvalues at -1 (they come in pairs): each pair is a half turn in its plane"""
    T, Z = sl.schur(Q, output="real"); n = len(Q); W = np.zeros_like(Q); i = 0; alone = []
    while i < n:
        if i + 1 < n and abs(T[i + 1, i]) > 1e-9: a = np.arctan2(T[i + 1, i], T[i, i]); W[i + 1, i], W[i, i + 1] = a, -a; i += 2
        else:
            if T[i, i] < 0: alone.append(i)
            i += 1
    if len(alone) % 2: raise ValueError("a reflection: no rotation leads there")
    for a, b in zip(alone[::2], alone[1::2]): W[b, a], W[a, b] = np.pi, -np.pi
    return Z @ W @ Z.T


class Flow:
    """a fitted affine edit of shapes/fields.py at any time t: t = 1 is the edit (up to the repair of the rotation), 0 nothing, -1 the way back"""
    def __init__(self, edit):
        self.U = edit.U.double(); G, mx, my = (x.double().cpu().numpy() for x in (edit.G, edit.mx, edit.my)); self.rest = edit.rest.double(); S = edit.Sx.double().cpu().numpy(); w, V = np.linalg.eigh(S); _, M, self.part = real_log(G, V @ np.diag(np.sqrt(w)) @ V.T)
        r = len(G); A = np.eye(r + 1); A[:r, :r] = M; A[:r, r] = my - M @ mx; self.L = np.real(sl.logm(A)); self.eig = np.linalg.eigvals(M); self.error = float(np.abs(sl.expm(self.L) - A).max() / np.abs(A).max()); self.r = r; self.seen = {}

    def at(self, t):
        if t not in self.seen: self.seen[t] = torch.tensor(sl.expm(t * self.L), device=self.U.device)
        return self.seen[t]

    def __call__(self, h, t):
        E = self.at(float(t)); z = h.double() @ self.U; y = z @ E[:self.r, :self.r].T + E[:self.r, self.r]; return (h.double() + (y - z) @ self.U.T + t * self.rest).to(h)


def least(M, R, want, damp=1e-6, soft=None):
    """argmin u'Mu with R u = want. M [k, k] how much a mixture disturbs, R [m, k] what it does to each answer. Rows that say the same thing are not a problem, rows that contradict each other raise.
    soft: weight of the misses instead of the hard condition: argmin u'Mu + |R u - want|^2 / soft"""
    M, R, want = (np.asarray(x, float) for x in (M, R, want)); M = (M + M.T) / 2; M = M + damp * np.trace(M) / len(M) * np.eye(len(M)); MR = np.linalg.solve(M, R.T); S = R @ MR
    if soft is not None: return MR @ np.linalg.solve(S + soft * np.eye(len(S)), want)
    y = np.linalg.pinv(S, rcond=1e-10) @ want; u = MR @ y
    if np.abs(R @ u - want).max() > 1e-6 * max(1, np.abs(want).max()): raise ValueError("these conditions cannot be met together")
    return u


def retained(M, R, i, protect, damp=1e-6):
    """how far answer i can be moved with one unit of disturbance: freely, and with the answers in `protect` held still. -> free, held, held / free"""
    M, R = np.asarray(M, float), np.asarray(R, float); M = (M + M.T) / 2; M = M + damp * np.trace(M) / len(M) * np.eye(len(M)); S = R @ np.linalg.solve(M, R.T); free = float(np.sqrt(max(S[i, i], 0)))
    P = list(protect); left = S[i, i] - S[i, P] @ np.linalg.pinv(S[np.ix_(P, P)], rcond=1e-10) @ S[P, i] if P else S[i, i]; held = float(np.sqrt(max(left, 0))); return free, held, held / free if free else 0.


def bound(p, q):
    """nats: no way of writing that takes the chance of an event from p to q has a smaller KL(new || old)"""
    p, q = (float(np.clip(x, 0, 1)) for x in (p, q)); f = lambda a, b: 0. if a == 0 else float("inf") if b == 0 else a * np.log(a / b); return f(q, p) + f(1 - q, 1 - p)


def fisher(dl, p):
    """dl [k, places, words]: change of the logits by each of k pushes (per unit), p [places, words] their chances before -> [k, k], the mean over places of dl (diag p - p p') dl': u'Fu / 2 is the KL of a small mixture u"""
    m = torch.einsum("kpw,pw->kp", dl, p); return (torch.einsum("apw,pw,bpw->ab", dl, p, dl) - m @ m.T) / len(p)
