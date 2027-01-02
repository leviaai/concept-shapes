"""Y11: a fixed edit of 8 tokens' memory, averaged over the 24 families of Y6, on the 16 held-out ones. No donor text for the story that is edited.
    python -m phase3.feeling MODEL [stories a family] [rows a batch] [seed]     -> results/phase3/<model>/feeling.npz, data/phase3/<model>/feeling_texts.json   (then: phase3.motive judge MODEL feeling)"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from phase2.events import EVENTS
from .average import SAME, Aligned
from .core import Bench
from .motive import rows, table
from .motives import FIRST, M

LAYER = 15


class Edit(Aligned):
    def both(self, q):
        """keys and values, and the states behind LAYER, at the eight tokens"""
        S = []; h = self.b.lab.L[LAYER].register_forward_hook(lambda _, __, o: S.append((o[0] if isinstance(o, tuple) else o)[self.r, self.ix].float()))
        try: V = self.take(q)
        finally: h.remove()
        return V.float(), S[0]

    def own(self, q):
        if not hasattr(self, "_own"): self._own = {}
        if q not in self._own: self._own[q] = self.take(q).float()
        return self._own[q]

    def edit(self, arm, f):
        """arm = (version, what is added to keys and values [n, parts, 8, width], what is added to the states [n, 8, width])"""
        q, V, S = arm; H = []; W = None if V is None else self.own(q) + V          # set relative to the CLEAN entries, as in Y9: later tokens that have read an edited one do not pile up
        def kv(i): return lambda _, __, o: o.index_put((self.r, self.ix), W[:, i].to(o.dtype)) if o.shape[1] == self.w else o
        def st(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == self.w: h[self.r, self.ix] += S.to(h.dtype)
            return o
        if V is not None: H += [getattr(self.b.lab.L[l].self_attn, a).register_forward_hook(kv(i)) for i, (l, a) in enumerate(self.parts())]
        if S is not None: H.append(self.b.lab.L[LAYER].register_forward_hook(st))
        try: return f(q, None)
        finally: [h.remove() for h in H]


def fixed(b, size, seed):
    """half the mean difference, good feeling - bad feeling, over the 24 families; the same with the families' signs at random, at the same size"""
    R = rows(4, seed); [r.update(after=[SAME, r["after"][1]]) for r in R]; g = torch.Generator().manual_seed(0); sg = (torch.rand(FIRST, generator=g) < .5).float() * 2 - 1; D = [0, 0]; E = 0; n = len(R)
    for a in range(0, n, size):
        r = R[a:a + size]; B = Edit(b, r); (vf, sf), (va, sa) = B.both("for"), B.both("against"); w = torch.tensor([2. * q["well"] - 1 for q in r], device=0); z = torch.tensor([float(sg[q["k"]]) for q in r], device=0); D[0] = D[0] + ((vf - va) * w[:, None, None, None]).sum(0) / (2 * n); D[1] = D[1] + ((sf - sa) * w[:, None, None]).sum(0) / (2 * n); E = E + ((vf - va) * (w * z)[:, None, None, None]).sum(0) / (2 * n)
    return D[0], D[1], E / E.norm(dim=-1, keepdim=True).clamp(min=1e-6) * D[0].norm(dim=-1, keepdim=True)


def main(model, per=2, size=64, seed=81, name="feeling", second=""):
    """second: other stories of the same held-out families, twice the block again, and a random block with the real one taken out (the random signs of the first run kept a part of it)"""
    t0 = time.time(); per, size = int(per), int(size); b = Bench(model, 8); V, S, X = fixed(b, 48, 61); print("bank", round(time.time() - t0), flush=True); R = rows(per, int(seed), range(FIRST, len(M))); [r.update(after=[SAME, r["after"][1]]) for r in R]; O, TX = {}, []; put = lambda c, i, v: O.setdefault(c, np.full(len(R), np.nan)).__setitem__(i, v.float().cpu().numpy())
    if second: g = torch.Generator(device=0).manual_seed(5); Y = torch.randn(V.shape, generator=g, device=0); U = V / V.norm(dim=-1, keepdim=True).clamp(min=1e-6); unit = lambda Z: (lambda z: z / z.norm(dim=-1, keepdim=True).clamp(min=1e-6) * V.norm(dim=-1, keepdim=True))(Z - (Z * U).sum(-1, keepdim=True) * U); X1, Y1 = unit(X), unit(Y)
    def arms(r):
        n = len(r); w = torch.tensor([2. * q["well"] - 1 for q in r], device=0); C = {"none|": ("none", None, None), "control|": ("other", None, None)}
        for d, s in (("for", 1), ("against", -1)): k = lambda v, u: (u * s * w).view(-1, *[1] * v.dim()) * v[None]; C |= {f"visible|{d}": (d, None, None), f"fixed x1|{d}": ("none", k(V, 1), None), f"fixed x2|{d}": ("none", k(V, 2), None), f"fixed x3|{d}": ("none", k(V, 3), None), f"random signs x2|{d}": ("none", k(X, 2), None), f"one layer x4|{d}": ("none", None, k(S, 4))} if not second else {f"visible|{d}": (d, None, None), f"fixed x2|{d}": ("none", k(V, 2), None), f"random signs, real part out, x2|{d}": ("none", k(X1, 2), None), f"noise x2|{d}": ("none", k(Y1, 2), None)}
        return C
    for a in range(0, len(R), size):
        r = R[a:a + size]; ix = np.arange(a, a + len(r))
        for who in "ab":
            B = Edit(b, r, "{" + who + "} felt")
            for c, v in arms(r).items(): p = B.edit(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} {who}", ix, (p * b.pv).sum(1) / p.sum(1))
    O["well"], O["event"] = np.array([r["well"] for r in R]), np.array([r["k"] for r in R]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/{name}.npz", **O); torch.save(dict(kv=V.half().cpu(), states=S.half().cpu(), random=X.half().cpu()), f"{HERE}/data/phase3/{short(model)}/{name}_block.pt"); print("probe", round(time.time() - t0), flush=True); table(model, name)
    for a in range(0, len(R), size):
        r = R[a:a + size]; B = Edit(b, r)
        for c, v in arms(r).items(): TX += [dict(kind=c, i=q["i"], k=q["k"], well=q["well"], good=q["good"], names=(q["a"], q["b"]), fact=(M[q["k"]][5].replace("{A}", q["a"]), EVENTS[q["f"]][3].replace("{A}", q["b"])), wish=M[q["k"]][6].replace("{A}", q["a"]), text=t) for q, t in zip(r, B.edit(v, lambda q, m: B.write(q, m, seed=a)))]
        json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json", "w"), ensure_ascii=False); print("written", a + len(r), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
