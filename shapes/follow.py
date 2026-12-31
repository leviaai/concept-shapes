"""Edits that use the shape, judged on values they have never met.
    python -m shapes.follow MODEL   -> results/follow_<model>.json

For every step (March -> April) BOTH values are taken out of everything that is fitted. What is left:
  mean, affine, ridge   as in fields.py, from the other steps
  along     the curve through the other values (line, arc, ring, more harmonics): READ where the state stands, add the difference between two points of the curve, times a gain
  read+J++  READ where the state stands with the same reader, then trade the word there for the word one step on, in J++ directions (lens.py). Needs only the names of the values
  told+J++  the same, told where it stands: what the reader costs
The reader: ridge from states to the coordinate of the shape (angle, or place on the scale), fitted without the two values. Nobody tells it that the state is a value it does not know."""
import argparse, json, os
import torch
from .fields import fit
from .lens import swap, vectors, weigh
from .record import HERE
from .steer import TASK, Bench, Lab, better


def basis(c, s, order):
    """points of the curve at the places s"""
    if c.cyclic: w = 2 * torch.pi * s[:, None] / c.period * torch.arange(1, order + 1, device=s.device); return torch.cat([w.cos(), w.sin()], 1)
    m = (len(c.values) - 1) / 2; return ((s[:, None] - m) / m) ** torch.arange(1, order + 1, device=s.device)


def solve(X, Y, ridge):
    """Y ~ (X - mean) W + mean, by the smaller of the two systems"""
    x, y = X - X.mean(0), Y - Y.mean(0); K = x @ x.T if len(x) < x.shape[1] else x.T @ x; K = K + ridge * K.trace() / len(K) * torch.eye(len(K), device=K.device, dtype=K.dtype)
    W = x.T @ torch.linalg.solve(K, y) if len(x) < x.shape[1] else torch.linalg.solve(K, x.T @ y); return lambda h: (h - X.mean(0)) @ W + Y.mean(0), W


def reader(c, H, keep, ridge=.1):
    """H [sentences, values, width] -> place(h): where on the shape, a real number"""
    s = torch.tensor([c.coord[v] for v in keep], device=H.device, dtype=torch.float64); f, _ = solve(H[:, keep].double().flatten(0, 1), basis(c, s, 1 if c.cyclic else 2).repeat(len(H), 1), ridge)

    def place(h):
        q = f(h.double())
        if c.cyclic: return torch.atan2(q[:, 1], q[:, 0]) * c.period / (2 * torch.pi) % c.period
        g = torch.linspace(0, len(c.values) - 1, 91, device=h.device, dtype=torch.float64); return g[torch.cdist(q, basis(c, g, 2)).argmin(1)]
    return place


def along(c, H, keep, step, order, gain):
    s = torch.tensor([c.coord[v] for v in keep], device=H.device, dtype=torch.float64); _, W = solve(basis(c, s, order), H[:, keep].double().mean(0), 1e-3); place = reader(c, H, keep); top = len(c.values) - 1

    def edit(h, v=None):
        p = place(h); q = p + step; q = q if c.cyclic else q.clamp(max=top); return h + (gain * (basis(c, q, order) - basis(c, p, order)) @ W).to(h)
    return edit


def read_swap(c, H, keep, step, V, gain, told=False):
    place = reader(c, H, keep); e = swap(V, gain); n = len(c.values); to = lambda v: (v + step) % n if c.cyclic else min(v + step, n - 1)

    def edit(h, v=None):
        p = v if told else (place(h).round().long() % n if c.cyclic else place(h).round().long()); return e(h, p, lambda x: to(x) if to(x) != x else x - 1) if len(h) else h
    return edit


def go(lab, name):
    B = Bench(lab, name); c, H, src, nxt = B.c, B.H, B.src, B.nxt; C = vectors(lab, B.words, H, B.layers, ("J++",), keep_clusters=True)["J++"]; rest = {o: [v for v in range(B.V) if v not in (o, nxt(o))] for o in src}; J = {(l, o): weigh(C[l], H[:, :, l], rest[o]) for l in B.layers for o in src}
    acc = {l: float(torch.stack([(lambda d: (torch.minimum(d, B.V - d) if c.cyclic else d) <= .5)((reader(c, H[:, :, l], rest[o])(H[:, o, l]) - o).abs()) for o in src]).double().mean()) for l in B.layers}

    def make(kind, l, k, o):
        h = H[:, :, l]
        if kind == "along": return along(c, h, rest[o], B.step, *k)
        if "J++" in kind: return read_swap(c, h, rest[o], B.step, J[l, o], k, kind.startswith("told"))
        s = [v for v in src if v in rest[o] and nxt(v) in rest[o]]; f = fit(h[:, s].flatten(0, 1), h[:, [nxt(v) for v in s]].flatten(0, 1), kind, 1 if kind == "mean" else k); return (lambda x, v: x + k * (f(x) - x)) if kind == "mean" else (lambda x, v: f(x))

    def whole(kind, l, k):
        E = {o: make(kind, l, k, o) for o in src}

        def edit(h, v):
            out = h.clone()
            for o in v.unique().tolist(): i = v == o; out[i] = E[o](h[i], v[i])
            return out
        return edit
    R = dict(reader={str(l): round(a, 3) for l, a in acc.items()}); print(f"{name}: a value it never met is put in the right place (half a step), by layer:", R["reader"], flush=True)
    for kind, knobs in {"mean": (1, 2, 4, 8, 16), "affine": (4, 11), "ridge": (4, 11), "along": [(o, g) for o in ((1, 3) if c.cyclic else (1, 2)) for g in (1, 2, 4, 8)], "read+J++": (2, 4, 8, 16), "told+J++": (2, 4, 8, 16)}.items():
        v, l, k = max([(B.judge("val", l, whole(kind, l, k)), l, k) for l in B.layers for k in knobs], key=better); r = B.judge("test", l, whole(kind, l, k)); R[kind] = dict(r, layer=l, knob=k); print(f"{name:12s} {kind:9s} L{l:<2d} {str(k):8s} reach {r['reach']:5.2f} kept {r['kept']:.2f} clean {r['clean']:5.2f}", flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); f = f"{HERE}/results/follow_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}; print(a.model)
    for n in a.concepts.split(","): O[n] = go(lab, n); json.dump(O, open(f, "w"), indent=1)
