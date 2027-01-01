"""Edits written into the WEIGHTS: no hook, the model file itself is changed. What do they cost against the same edit at runtime?
    python -m shapes.bake MODEL [--concepts quality,temperature,happiness]    -> results/bake_<model>.json

Move the concept (three values up)
  bias       a steering vector is a bias on the output of one MLP. Exactly the vector that is always on
  neurons    the affine map as 2 (r + 1) extra neurons of one MLP. silu(z) - silu(-z) = z, so a pair of them is a linear map. Always on
  +detector  the same neurons with a switch: (silu(kz + c) - silu(kz)) / c is 0 for z << 0 and 1 for z >> 0; z = the detector (is this token a value of the concept?). The other factor of the gated MLP carries the map
Remove the concept (every value reads as the average one)
  project    W <- (I - v v') W for everything that writes into the stream, v = the line of the concept: directional ablation, "abliteration" (Arditi et al. 2024)
  project, norms kept   the same, and every column gets its old length back
  neurons + detector    the map "value -> average value" as neurons behind the detector
moved   as `clean` in steer.py. removed: 1 - slope of the ratings against the ratings before (1 = all values get the same rating), only counted with name and city intact (kept)
text KL, MMLU, changed: as in quality.py. The neurons read the state behind the norm of the MLP, so the map is fitted again there."""
import argparse, copy, json, os
import torch
from .fields import fit
from .quality import General, detector, forward
from .record import HERE
from .steer import Bench, Lab, better


class Wider(torch.nn.Module):
    """an MLP with extra neurons that have biases. They are buffers: they are saved and moved with the model (until 2027-01-01 11:34 UTC they were not)"""
    def __init__(self, mlp, gate, gb, up, ub, down, bias=None):
        super().__init__(); self.mlp = mlp; [self.register_buffer("x_" + n, None if x is None else x.detach().float().clone()) for n, x in dict(gate=gate, gb=gb, up=up, ub=ub, down=down, bias=bias).items()]

    def forward(self, x):
        g, gb, u, ub, d, b = self.x_gate, self.x_gb, self.x_up, self.x_ub, self.x_down, self.x_bias; y = self.mlp(x)
        if g is not None: f = x.float(); y = y + ((torch.nn.functional.silu(f @ g.T + gb) * (f @ u.T + ub)) @ d).to(y.dtype)
        return y if b is None else y + b.to(y.dtype)


def solve(X, Y, ridge=1e-2):
    X, Y = X.double(), Y.double(); mx, my = X.mean(0), Y.mean(0); x, y = X - mx, Y - my; K = x @ x.T; W = x.T @ torch.linalg.solve(K + ridge * K.trace() / len(K) * torch.eye(len(K), device=K.device, dtype=K.dtype), y); return W, my - mx @ W


def neurons(X, D, det=None, r=11, c=1.):
    """X [n, width]: what the MLP reads; D [n, width]: what has to be added. det (w, t): open where x w > t"""
    U = torch.linalg.svd(D.double(), full_matrices=False)[2][:r + 1]; W, b = solve(X, D.double() @ U.T)
    if det is None: one = torch.zeros(len(U), X.shape[1], device=X.device, dtype=torch.double); return dict(gate=torch.cat([W.T, -W.T]), gb=torch.zeros(2 * len(U), device=X.device), up=torch.cat([one, one]), ub=torch.cat([torch.ones(len(U)), -torch.ones(len(U))]).to(X.device), down=torch.cat([U, U]), bias=b @ U)
    w, t = det; k = 60. / (X.double() @ w - t).mean().abs(); g = (k * w)[None].expand(2 * len(U), -1); return dict(gate=g, gb=torch.cat([torch.full((len(U),), c - k * t), torch.full((len(U),), -k * t)]).to(X.device), up=torch.cat([W.T, W.T]), ub=torch.cat([b, b]), down=torch.cat([U / c, -U / c]))


class Baked:
    """with Baked(lab, layer, **weights): the model with the new weights, no hook"""
    def __init__(self, lab, l, **w): self.lab, self.l, self.w = lab, l, w
    def __enter__(self): self.old = self.lab.L[self.l].mlp; self.lab.L[self.l].mlp = Wider(self.old, **{**dict.fromkeys(("gate", "gb", "up", "ub", "down")), **self.w}).to(next(self.old.parameters()).device)
    def __exit__(self, *_): self.lab.L[self.l].mlp = self.old


class Projected:
    def __init__(self, lab, v, norms): self.lab, self.v, self.norms = lab, (v / v.norm()).float(), norms
    def __enter__(self):
        m = self.lab.m.model; self.W = [m.embed_tokens.weight] + [w for l in m.layers for w in (l.self_attn.o_proj.weight, l.mlp.down_proj.weight)]; self.old = [w.data.cpu().clone() for w in self.W]; self.tied = self.lab.m.lm_head.weight is m.embed_tokens.weight
        for i, w in enumerate(self.W):
            for j in range(0, w.shape[1 if i else 0], 8192):  # every column is what one neuron (or one token) writes; in pieces, for the memory
                c = (slice(None), slice(j, j + 8192)) if i else (slice(j, j + 8192),); f = w.data[c].float(); f = f if i else f.T; n = f.norm(dim=0); f = f - self.v[:, None] @ (self.v[None] @ f); f = f * n / f.norm(dim=0).clamp_min(1e-9) if self.norms else f; w.data[c] = (f if i else f.T).to(w.dtype)
        if self.tied: self.lab.m.lm_head.weight = torch.nn.Parameter(self.old[0].cuda(), requires_grad=False)      # the output keeps its own directions
    def __exit__(self, *_):
        for w, o in zip(self.W, self.old): w.data.copy_(o)
        if self.tied: self.lab.m.lm_head.weight = self.lab.m.model.embed_tokens.weight


def ratings(B, part):
    P, base = B.D[part]; lo = B.lab.run(P).reshape(base.shape); a, b = B.say(base[:, :, 0]).double(), B.say(lo[:, :, 0]).double(); ok = (lo[:, :, 1:].argmax(3) == base[:, :, 1:].argmax(3)).all(2).float().mean().item(); a = a - a.mean(); return dict(removed=round(1 - ((a * (b - b.mean())).sum() / (a * a).sum()).item(), 4), kept=round(ok, 4))


def go(lab, G, inner, name, only=""):
    B = Bench(lab, name); H, src, nxt = B.H, B.src, B.nxt; P5 = lab.prompts(name, "fit", 5); X = inner.run(lab.prompts(name, "fit", 30), states=True); X = X.reshape(30, B.V, *X.shape[1:]); R = {}; layers = B.layers[:3]; det, open_ = {}, {}
    for l in layers:                                        # the detector of quality.py, on what the MLP reads
        z = []
        for ix, _, g in forward(inner, [p[0] for p in P5], grab=[l]):
            at = 0
            for i in ix: n = len(P5[i][0]) - 1; k = torch.ones(n, dtype=torch.bool, device=0); k[P5[i][1] - 1] = False; z.append(g[l][at:at + n][k]); at += n
        a, n = X[:, :, l].flatten(0, 1).double(), torch.cat([G.inner[l].cuda(), torch.cat(z)]).double(); A = torch.cat([a, n]); y = torch.cat([torch.ones(len(a)), -torch.ones(len(n))]).double().cuda(); m = A.mean(0); K = (A - m).T @ (A - m); w = torch.linalg.solve(K + .01 * K.trace() / len(K) * torch.eye(len(K), device=0, dtype=K.dtype), (A - m).T @ (y - y.mean())); q = n @ w; det[l] = (w, torch.maximum(q.quantile(.999), ((a @ w).mean() + q.mean()) / 2))
        o = lambda h, l=l: h.double() @ det[l][0] > det[l][1]; open_[l] = (round(o(a).double().mean().item(), 3), round(o(G.inner_test[l].cuda()).double().mean().item(), 5))

    def pairs(l, k, move=True):
        s = src if move else list(range(B.V)); h = H[:, s, l].flatten(0, 1)
        if move: f = fit(h, H[:, [nxt(v) for v in s], l].flatten(0, 1), "affine", k); d = f(h) - h
        else: d = (H[:, :, l].mean(1, keepdim=True) - H[:, :, l]).flatten(0, 1)
        return X[:, s, l].flatten(0, 1), d

    def row(kind, T, make, test, extra=None):
        v, l, k = max(T, key=lambda t: t[0]["score"])
        with make(l, k): r = dict(test(), layer=l, knob=k, **G.cost(None, None))
        if extra: r["open"] = open_[l]
        R[kind] = r; print(f"{name:12s} {kind:28s} L{l:<2d} {str(k):5s} " + (f"moved {r['clean']:5.2f}" if "clean" in r else f"removed {r['removed']:5.2f} kept {r['kept']:.2f}") + f" | text KL {r['text_kl']:.4f} | MMLU {100 * r['mmlu_before']:.1f} -> {100 * r['mmlu']:.1f}, changed {100 * r['changed']:.1f} %" + (f" | open: value {open_[l][0]} text {open_[l][1]}" if extra else ""), flush=True)

    def tried(make, grid, val):
        T = []
        for l in layers:
            for k in grid:
                with make(l, k): r = val()
                T.append((dict(r, score=r["clean"] if "clean" in r else r["removed"] - 2 * max(0, .95 - r["kept"])), l, k))
        return T
    mv, mt = (lambda: B.judge("val", None, None)), (lambda: B.judge("test", None, None)); rv, rt = (lambda: ratings(B, "val")), (lambda: ratings(B, "test"))
    step = {l: (H[:, [nxt(v) for v in src], l] - H[:, src, l]).mean((0, 1)) for l in layers}; line = {l: H[:, B.V // 2:, l].mean((0, 1)) - H[:, :B.V // 2, l].mean((0, 1)) for l in layers}
    for kind, make, grid, val, test, ex in (
            ("move: bias", lambda l, k: Baked(lab, l, bias=k * step[l]), (.5, 1, 2, 4), mv, mt, 0),
            ("move: neurons", lambda l, k: Baked(lab, l, **neurons(*pairs(l, k), r=k)), (4, 11), mv, mt, 0),
            ("move: neurons + detector", lambda l, k: Baked(lab, l, **neurons(*pairs(l, k), det=det[l], r=k)), (4, 11), mv, mt, 1),
            ("remove: project", lambda l, k: Projected(lab, line[l], False), (1,), rv, rt, 0),
            ("remove: project, norms kept", lambda l, k: Projected(lab, line[l], True), (1,), rv, rt, 0),
            ("remove: neurons + detector", lambda l, k: Baked(lab, l, **neurons(*pairs(l, k, False), det=det[l], r=k)), (6, 11), rv, rt, 1)):
        if kind.startswith(only): row(kind, tried(make, grid, val), make, test, ex)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default="quality,temperature,happiness"); p.add_argument("--only", default="", help="move or remove"); a = p.parse_args(); lab = Lab(a.model); inner = copy.copy(lab); inner.L = [l.post_attention_layernorm for l in lab.L]; layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4)}); G = General(lab, layers)
    from .quality import wiki
    G.inner = {l: torch.cat([g[l].cpu() for _, _, g in forward(inner, wiki(lab.tok, 64, 40), grab=[l])]) for l in layers}; G.inner_test = {l: torch.cat([g[l].cpu() for _, _, g in forward(inner, G.text, grab=[l])]) for l in layers}; f = f"{HERE}/results/bake_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}; print(a.model, flush=True)
    for n in a.concepts.split(","): O.setdefault(n, {}).update(go(lab, G, inner, n, a.only)); json.dump(O, open(f, "w"), indent=1)
    assert abs((G.answers() == G.base).float().mean().item() - 1) < .01, "the model was not put back"
