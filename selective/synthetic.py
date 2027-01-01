"""Made-up states with known parts (CPU, about ten seconds). They say when an idea of Selective-steering.md CAN work, never that it does in a model.
    python -m selective.synthetic      -> results/selective/synthetic.json"""
import json, os
import numpy as np, torch
from shapes.fields import fit
from shapes.record import HERE
from .maths import D, Address, basis, commitment, gate, moves

WIDTH = 256


def who(leak, crossed, seed, n=32, role=1.):
    """Is this the slot to edit? state = role + value (in the directions the writer uses) + leak * value (in others, as another wording would put it) + noise. Training: slot A holds values 0-5 and B 6-11 in all but `crossed` of n pairs; test: the other way round.
    -> accuracy of the ordinary gate, one blind to the writer, one blind to every direction in which the value is seen to move in crossed examples of both wordings"""
    g = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(*s, generator=g, dtype=D); r = R(WIDTH); r = r / r.norm() * role; V, L = R(WIDTH, 12) / WIDTH ** .5 * 3, R(WIDTH, 12) / WIDTH ** .5 * 3 * leak
    def states(v, a, lk): return V.T[v] + lk * L.T[v] + a[:, None] * r + R(len(v), WIDTH) * .05
    def pairs(n, flip): lo, hi = torch.randint(0, 6, (n,), generator=g), torch.randint(6, 12, (n,), generator=g); A, B = torch.where(flip, hi, lo), torch.where(flip, lo, hi); a = torch.tensor([1., -1.], dtype=D).repeat_interleave(n); return states(torch.cat([A, B]), a, 1.), a
    v = torch.arange(12).repeat(6); one = torch.ones(len(v), dtype=D); h = states(v, one, 0.); e = fit(h, states(v.roll(-1), one, 0.), "affine", 11)
    x, y = pairs(n, torch.arange(n) < crossed); t, yt = pairs(400, torch.ones(400, dtype=torch.bool)); O = {}
    seen = [torch.stack([s[v == i].mean(0) for i in range(12)], 1) for s in (states(v, one, 0.), states(v, one, 1.))]; value = basis(*[s - s.mean(1, keepdim=True) for s in seen], tol=1e-2)
    for k, B in (("ordinary", None), ("blind to the writer", moves(e)), ("blind to the value", value)): w, b = gate(x, y, B); O[k] = float(((t @ w + b > 0) == (yt > 0)).double().mean())
    return O


def ring(v, noise, seed):
    """+1 on a ring of v values, run once, twice, three times: distance to the right anchor in units of the distance between neighbours"""
    g = torch.Generator().manual_seed(seed); R = lambda *s: torch.randn(*s, generator=g, dtype=D); M = R(WIDTH, v) / WIDTH ** .5 * 3; i = torch.arange(v).repeat(30); x = M.T[i] + noise * R(len(i), WIDTH) / WIDTH ** .5; t = M.T[i] + noise * R(len(i), WIDTH) / WIDTH ** .5; y = M.T[(i + 1) % v] + noise * R(len(i), WIDTH) / WIDTH ** .5
    e = fit(x, y, "affine", v - 1); A = Address(torch.stack([x[i == j].mean(0) for j in range(v)], 1)); p = torch.arange(v).roll(-1); O = {}; near = lambda h, s: float((torch.cdist(h, M.T).argmin(1) == (i + s) % v).double().mean()); off = lambda h, s: float((h - t - (M.T[(i + s) % v] - M.T[i])).norm(dim=1).mean() / (M.T - M.T[p]).norm(dim=1).mean())
    for k, f in (("affine, always a rotation", e), ("address and residual", lambda h: A.permute(h, p))):
        h = t
        for s in (1, 2, 3): h = f(h); O[f"{k}, {s}"] = (near(h, s), off(h, s))
    return O


def dial(err, seed, n=4000):
    """a dial that reads the start and then closes the gap to 8 by `share`: error of where the state ends, for a reader with a typical error `err`"""
    g = np.random.default_rng(seed); s = g.uniform(0, 9, n); r = s + g.normal(0, err, n); return {f"{share:g}": float(np.abs(s + share * (8 - r) - (s + share * (8 - s))).mean()) for share in (.5, .7, 1.)}


def curse(draws, seed, n=4000):
    """pick the best of 4 decisions by `draws` futures each: what the same draws promise and what new ones give"""
    g = np.random.default_rng(seed); p = g.beta(2, 3, (n, 4)); k = g.binomial(draws, p) / draws; b = (k + 1e-6 * g.random(k.shape)).argmax(1); i = np.arange(n); return float(k[i, b].mean()), float(p[i, b].mean()), float(p.mean()), float(p.max(1).mean())


def prefixes(n, draws, seed):
    """spread of the commitment estimate over repeated studies with n prefixes and `draws` futures each; truth: .1 or .7 with equal chance, A = .625"""
    g = np.random.default_rng(seed); return [commitment(g.binomial(draws, g.choice([.1, .7], n)), draws)[1] for _ in range(300)]


def main():
    torch.set_num_threads(8); O = dict(note="synthetic states, no language model"); mean = lambda L: {k: round(float(np.mean([x[k] for x in L])), 3) for k in L[0]}
    print("WHO. accuracy on reversed pairs; leak = value seen outside the writer's directions; crossed = counterexamples among 32 training pairs")
    O["who"] = {f"leak {l}, crossed {c}": mean([who(l, c, s) for s in range(10)]) for l in (0, .3, 1.) for c in (0, 2, 8, 16)}; [print(f"  {k:24s}", v) for k, v in O["who"].items()]
    O["ring"] = {f"{v} values, noise {n}": {k: [round(float(np.mean([x[k][j] for x in L])), 3) for j in (0, 1)] for k in L[0]} for v in (7, 12) for n in (.3, 1.5) for L in [[ring(v, n, s) for s in range(5)]]}; print("RING. share on the right anchor, distance from the right state")
    for k, v in O["ring"].items(): print(" ", k); [print(f"    {a:32s}", b) for a, b in v.items()]
    O["dial"] = {f"reader off by {e}": dial(e, 0) for e in (.5, 1, 2)}; print("DIAL. error of the end point by share of the gap closed"); [print(" ", k, v) for k, v in O["dial"].items()]
    O["best of four"] = {f"{d} draws": [round(x, 3) for x in curse(d, 0)] for d in (4, 8, 32)}; print("BEST OF FOUR. promised, given, plain, perfect choice:", O["best of four"])
    O["commitment"] = {f"{n} prefixes, {d} futures": [round(float(f(prefixes(n, d, 0))), 3) for f in (np.mean, np.std)] for n in (30, 100) for d in (4, 16)}; print("COMMITMENT (truth .625). mean and spread of the estimate:", O["commitment"])
    os.makedirs(f"{HERE}/results/selective", exist_ok=True); json.dump(O, open(f"{HERE}/results/selective/synthetic.json", "w"), indent=1)


if __name__ == "__main__": main()
