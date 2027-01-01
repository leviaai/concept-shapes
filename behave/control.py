"""The controller, apart from any model: numbers in, a signed strength out. Everything here runs on the CPU and is tested in tests/test_behave.py.

Strength u is counted in lengths of the concept's vector (mean state of high minus low sentences): the edit adds u * D.
  Curve        open loop: a monotone response curve strength -> degree, fitted on rated development texts, and its inverse
  StartCurve   the same, moved by where the text starts (the reader's estimate of the source, known before anything is written)
  correction   one bounded feedback step (scalar, as in the brief);  Controller   the same for many rows at once, with feed-forward, dead zone, budget, soft gate
  Resets       where a new sentence starts, decided causally: "3.5" and "e.g." are not ends"""
import math
import numpy as np, torch


def correction(target, estimate, relevance, slope, *, threshold, deadband, ridge, cap, remaining):
    """a signed gain for one eligible site; 0 when it may not or need not act. A slope that is not positive is no slope: 0"""
    if not all(math.isfinite(v) for v in (target, estimate, relevance, slope)): return 0.0
    if relevance < threshold or remaining <= 0 or slope <= 0: return 0.0
    error = target - estimate
    if abs(error) <= deadband: return 0.0
    limit = min(cap, remaining); return max(-limit, min(limit, slope * error / (slope * slope + ridge)))


def pav(x, y, w=None):
    """isotonic regression (pool adjacent violators) -> sorted unique x, fitted y"""
    x, y = np.asarray(x, float), np.asarray(y, float); w = np.ones_like(y) if w is None else np.asarray(w, float); u = np.unique(x); m = np.array([np.average(y[x == v], weights=w[x == v]) for v in u]); n = np.array([w[x == v].sum() for v in u]); B = []
    for a, b in zip(m, n):
        B.append([a, b, 1])
        while len(B) > 1 and B[-2][0] > B[-1][0]: c = B.pop(); d = B.pop(); B.append([(c[0] * c[1] + d[0] * d[1]) / (c[1] + d[1]), c[1] + d[1], c[2] + d[2]])
    return u, np.concatenate([[b[0]] * b[2] for b in B]), m


def usable(U, low, high):
    """the strengths a curve is fitted on: those inside the safe range and the first one tried beyond it on each side, so that the line reaches the limit"""
    U = sorted(set(U)); e = 1e-6; hi = min([u for u in U if u >= high - e] or [max(U)]); lo = max([u for u in U if u <= low + e] or [min(U)]); return [u for u in U if lo <= u <= hi]


class Curve:
    """degree as a monotone function of strength. inverse(target): the smallest strength predicted to get closest to it; supported: is the target inside the range that was seen?"""
    def __init__(self, u, y):
        self.u, self.y, self.raw = pav(u, y); self.inversions = int((np.diff(self.raw) < 0).sum()); self.grid = np.linspace(self.u[0], self.u[-1], 321); self.shift = 0.

    def __call__(self, u): return np.interp(u, self.u, self.y)
    def predict(self, u, start=None): return self(u)

    def inverse(self, target, start=None):
        p = self.predict(self.grid, start); miss = np.abs(p - target); ok = miss <= miss.min() + .05; i = np.flatnonzero(ok)[np.abs(self.grid[ok]).argmin()]; return float(self.grid[i]), bool(p.min() - .25 <= target <= p.max() + .25)

    def slope(self, start=None): p = self.predict(self.grid, start); return max(0., round(float(np.polyfit(self.grid, p, 1)[0]), 6))


class StartCurve(Curve):
    """y = curve(u) + (b0 + b1 |u|)(start - mean start), ridge: a strong edit forgets where the text started. Without a start it is the plain curve"""
    def __init__(self, u, y, start, ridge=2.):
        super().__init__(u, y); u, y, s = (np.asarray(v, float) for v in (u, y, start)); ok = np.isfinite(s); self.mean = float(s[ok].mean()) if ok.any() else 0.; d = s[ok] - self.mean; X = np.stack([d, d * np.abs(u[ok])], 1); self.b = np.linalg.solve(X.T @ X + ridge * np.eye(2), X.T @ (y[ok] - Curve.__call__(self, u[ok]))) if ok.any() else np.zeros(2)

    def predict(self, u, start=None):
        p = self(u)
        if start is None or not np.isfinite(start): return p
        return np.maximum.accumulate(np.atleast_1d(np.clip(p + (self.b[0] + self.b[1] * np.abs(u)) * (start - self.mean), 0, 9))).reshape(np.shape(u))


class Resets:
    """Is this token the first of a new sentence? Known only from the tokens up to it: an end mark counts when white space, a quote or a new line follows, and not after a short abbreviation"""
    ABBR = {"mr", "mrs", "ms", "dr", "st", "e.g", "i.e", "etc", "vs", "no", "prof", "jr", "sr", "a.m", "p.m", "u.s", "approx"}

    @classmethod
    def starts(cls, before, piece):
        t = before.rstrip("\"'”’)*_ "); end = before.rstrip(" ")
        if end.endswith("\n") or piece.startswith("\n"): return bool(before.strip()) and not piece.strip() == "" or end.endswith("\n")
        if not t or t[-1] not in ".!?" or not (piece[:1].isspace() or before[-1:].isspace()): return False
        return t[-1] != "." or t[:-1].split()[-1].lower().lstrip("(\"'“") not in cls.ABBR if t[:-1].split() else True


class Controller:
    """for n rows, at every written token: step(reading, count, relevance) -> strength [n]. All settings are fixed before the first token; `target` never changes.
    u0 feed-forward strength, ff: is it used. feedback 0 (open loop), `slope` > 0: correction = slope e / (slope^2 + ridge), or kp: correction = kp e. prior: tokens' worth of trust in the plan before the reading counts. stop: no push at all while the reading is inside the dead zone
    soft: relevance scales the strength smoothly (width tau) instead of a threshold. budget: sum of |strength| over the text. cap: the strongest push up, low (negative; default -cap): the strongest push down"""
    def __init__(self, target, u0, *, ff=1., slope=None, kp=0., ridge=.25, deadband=.75, cap=10., low=None, budget=math.inf, prior=10., least=5, stop=0., soft=0., tau=.1, device=None):
        t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=device); self.target = t(target).clone(); n = len(self.target); f = lambda v: t(v).expand(n).clone(); self.u0, self.ff, self.kp, self.ridge, self.deadband, self.cap, self.left, self.prior, self.least, self.stop, self.soft, self.tau = map(f, (u0, ff, kp, ridge, deadband, cap, budget, prior, least, stop, soft, tau)); self.slope = f(0. if slope is None else slope); self.low = self.cap if low is None else -f(low)
        if (self.cap < 0).any() or (self.low < 0).any() or (self.left < 0).any() or (self.ridge <= 0).any(): raise ValueError("cap and budget have to be >= 0, ridge > 0")

    def step(self, reading, count, relevance, open_):
        """reading [n]: degree of the text so far, count [n]: its tokens, relevance [n]: detector minus threshold, open_ [n] bool"""
        known = torch.isfinite(reading) & (count >= self.least); miss = torch.where(known, self.target - torch.nan_to_num(reading), torch.zeros_like(reading)); e = miss * count / (count + self.prior); act = miss.abs() > self.deadband
        fb = torch.where(self.slope > 0, self.slope * e / (self.slope ** 2 + self.ridge), self.kp * e) * act; u = self.ff * self.u0 + fb; u = torch.where((self.stop > 0) & known & ~act, torch.zeros_like(u), u)
        u = u * torch.where(self.soft > 0, torch.sigmoid(relevance / self.tau), open_.float()); left = self.left.clamp(min=0); u = torch.maximum(torch.minimum(u, torch.minimum(self.cap, left)), -torch.minimum(self.low, left)); self.left = self.left - u.abs(); return u
