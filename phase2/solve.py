"""P14: the edit is solved for each text instead of taken from an average. A fixed counterweight (P11) takes back the other person's AVERAGE movement, but every text answers differently.
    python -m phase2.solve MODEL      -> results/selective-phase2/<model>/solve.json, data/phase2/<model>/solve_texts.json
One number x per place (everything said about both people after the set-up) and layer: how much of the feeling direction of that layer is added there. Four quantities of the model itself, each with its gradient in x: named person's feeling F0, the other's F1, log-odds of both facts F2, F3. Wanted: F0 = before + goal, the rest as before. Smallest change that does it to first order, a few times over:
    x <- x + J' (J J' + r)^-1 (wanted - F)
uniform    the same strength at all places of the named person (P8), strengths 1 to 6
solved     as above
solved, random    the same with random directions of the same length: if these reach the goal as well, hitting it says nothing. What counts is what was NOT solved for: the same feeling asked in other words, and what the model writes"""
import json, os, sys
import torch
from selective.ability import last
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import folder, short
from .implied import AGAIN, ORDER, Scene
from .whole import RATE

LAYERS, KIND, GROUPS = (11, 15, 19), "outcome and all after", ("event", "stop", "name", "after")


class Solver:
    def __init__(self, lab, S, D):
        self.lab, self.S, self.D = lab, S, D; [p.requires_grad_(False) for p in lab.m.parameters()]; self.P = [[(s, p) for s in (0, 1) for k in GROUPS for p in r["K"][s][k]] for r in S.R]; self.m = max(map(len, self.P)); self.own = torch.zeros(len(S.R), self.m, device=0); self.on = torch.zeros(len(S.R), self.m, device=0)
        for i, q in enumerate(self.P):
            for j, (s, _) in enumerate(q): self.on[i, j] = 1; self.own[i, j] = float(s == int(S.named[i]))

    def run(self, who, tails, x=None, n=0):
        """who: text of each row; x [rows, places, layers]"""
        S, lab = self.S, self.lab; X = [S.R[i]["x"] + t for i, t in zip(who, tails)]; w = max(map(len, X)); ids = torch.full((len(X), w), lab.tok.pad_token_id); m = torch.zeros_like(ids); row, col, pl, H = [], [], [], []
        for a, (t, i) in enumerate(zip(X, who)):
            o = w - len(t); ids[a, o:] = torch.tensor(t); m[a, o:] = 1
            for j, (_, p) in enumerate(self.P[i]): row.append(a); col.append(o + p); pl.append(j)
        if x is not None:
            row, col, pl = (torch.tensor(v, device=0) for v in (row, col, pl))
            for k, l in enumerate(LAYERS):
                def f(_, __, o, k=k):
                    h = o[0] if isinstance(o, tuple) else o
                    if h.shape[1] != w: return o
                    h = h.index_put((row, col), (x[row, pl, k][:, None] * self.D[k]).to(h.dtype), accumulate=True); return (h, *o[1:]) if isinstance(o, tuple) else h
                H.append(lab.L[l].register_forward_hook(f))
        try:
            if n: return [t.strip() for t in lab.tok.batch_decode(lab.m.generate(ids.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:], skip_special_tokens=True)]
            return lab.m(ids.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally: [h.remove() for h in H]

    def tail(self, i, q, ask=ORDER): r, (kind, other) = self.S.R[i], q; j = int(self.S.named[i]) ^ other; return self.S.E("\n\n" + (ask.format(r["names"][j]) if kind == "feel" else r["fact"][j] + " Answer with yes or no.") + self.lab.end)

    def value(self, lo, kind): return (lo[:, self.S.dig].softmax(-1) * torch.arange(10., device=0)).sum(1) if kind == "feel" else lo[:, self.S.yn[0]] - lo[:, self.S.yn[1]]

    def four(self, x=None, ask=ORDER, grad=False, size=16):
        """-> F [texts, 4], J [texts, 4, places, layers]"""
        n = len(self.S.R); F, J = torch.zeros(n, 4, device=0), torch.zeros(n, 4, self.m, len(LAYERS), device=0) if grad else None; Q = (("feel", 0), ("feel", 1), ("fact", 0), ("fact", 1))
        for a in range(0, n, size):
            ix = list(range(a, min(n, a + size))); who = [i for _ in Q for i in ix]; t = [self.tail(i, q, ask) for q in Q for i in ix]; z = None if x is None else x[who].detach().clone().requires_grad_(grad)
            with torch.set_grad_enabled(grad): lo = self.run(who, t, z); v = torch.stack([self.value(lo[k * len(ix):(k + 1) * len(ix)], q[0]) for k, q in enumerate(Q)], 1)
            if grad: J[a:a + len(ix)] = torch.autograd.grad(v.sum(), z)[0].reshape(4, len(ix), self.m, -1).transpose(0, 1)
            F[a:a + len(ix)] = v.detach()
        return F, J

    def solve(self, goal, steps=6, r=.02, most=6.):
        """goal [texts]: points the named person's feeling is to move"""
        n = len(self.S.R); x = torch.zeros(n, self.m, len(LAYERS), device=0); u = torch.tensor([1., 1., .3, .3], device=0); base = want = best = None
        for s in range(steps + 1):
            F, J = self.four(x, grad=s < steps)
            if s == 0: base = F; want = F.clone(); want[:, 0] = (F[:, 0] + goal).clamp(.3, 8.7)
            e = (want - F) * u; loss = e.pow(2).sum(1); best = (loss, x.clone()) if best is None else (torch.minimum(loss, best[0]), torch.where((loss < best[0])[:, None, None], x, best[1]))
            if s == steps: break
            A = (J * u[None, :, None, None] * self.on[:, None, :, None]).flatten(2).double(); G = A @ A.transpose(1, 2); dx = (A.transpose(1, 2) @ torch.linalg.solve(G + r * G.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(4, device=0, dtype=G.dtype) + 1e-9 * torch.eye(4, device=0, dtype=G.dtype), e[..., None].double())).reshape(x.shape).float(); dx = dx * (2.5 / dx.flatten(1).norm(dim=1).clamp(min=2.5))[:, None, None]; x = (x + dx).clamp(-most, most)
        return best[1], base


def main(model):
    lab = Lab(model); S0, S = Scene(lab, "fit", 240, 1), Scene(lab, "test", 120, 3); S.named = torch.arange(len(S.R), device=0) // 2 % 2; O = dict(model=model, layers=LAYERS); H = last(lab, [r["x"] for r in S0.R], grab=LAYERS, size=64); good = torch.tensor([r["good"] for r in S0.R], device=0); z = torch.stack([torch.stack([h[S0.places(KIND, s)[i]].mean(0) for s in (0, 1)]) for i, h in enumerate(H)]); D = z[good].mean(0) - z[~good].mean(0); g = torch.Generator(device=0).manual_seed(0); N = torch.randn(D.shape, generator=g, device=0); N = N / N.norm(dim=1, keepdim=True) * D.norm(dim=1, keepdim=True)
    V, VR = Solver(lab, S, D), Solver(lab, S, N); base, _ = V.four(); b2, _ = V.four(ask=RATE); way = torch.where(torch.tensor([r["good"][int(k)] for r, k in zip(S.R, S.named)], device=0), -1., 1.); T = []; X = {f"uniform x{k}": (V, k / len(LAYERS) ** .5 * way[:, None, None] * V.own[..., None].expand(-1, -1, len(LAYERS))) for k in (1, 2, 3, 4, 6)}
    for d in (2, 4): X[f"solved, {d} points"] = V, V.solve(d * way)[0]
    X["solved, random, 4 points"] = VR, VR.solve(4 * way)[0]
    for name, (M, x) in X.items():
        F, _ = M.four(x); F2, _ = M.four(x, ask=RATE); mv, od = (F[:, 0] - base[:, 0]) * way, (F[:, 1] - base[:, 1]).abs(); m2, o2 = (F2[:, 0] - b2[:, 0]) * way, (F2[:, 1] - b2[:, 1]).abs(); f = lambda v: round(float(v.double().mean()), 3); O[name] = dict(moved=f(mv), moved_spread=round(float(mv.std()), 2), right_way=f(mv > 0), other=dict(mean=f(od), median=round(float(od.median()), 2), p95=round(float(od.quantile(.95)), 2), worst=round(float(od.max()), 2)), fact_kept=f((F[:, 2] > 0) == (base[:, 2] > 0)), others_fact_kept=f((F[:, 3] > 0) == (base[:, 3] > 0)), asked_in_other_words=dict(moved=f(m2), right_way=f(m2 > 0), other=f(o2)), size=f((x * M.on[..., None]).pow(2).sum((1, 2)).sqrt()), at_the_other_person=f((x.pow(2).sum(-1) * (M.on - M.own)).sum(1) / (x.pow(2).sum(-1) * M.on).sum(1).clamp(min=1e-9))); print(f"{name:26s}", O[name], flush=True)
    write = lambda M, x: [t for a in range(0, len(S.R), 40) for t in M.run(list(range(a, min(len(S.R), a + 40))), [S.E("\n\n" + AGAIN + lab.end)] * len(S.R[a:a + 40]), None if x is None else x[a:a + 40], n=90)]
    with torch.inference_mode():
        for name in ("none", "uniform x3", "uniform x6", "solved, 2 points", "solved, 4 points", "solved, random, 4 points"):
            M, x = X.get(name, (V, None))
            for i, (r, t) in enumerate(zip(S.R, write(M, x))): j = int(S.named[i]); T.append(dict(i=i, kind=name, names=[r["names"][j], r["names"][1 - j]], good=[r["good"][j], r["good"][1 - j]], way=int(way[i]), fact=[r["fact"][j], r["fact"][1 - j]], text=t))
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(T, open(f"{HERE}/data/phase2/{short(model)}/solve_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/solve.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
