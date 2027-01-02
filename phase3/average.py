"""Y9: single matched differences against averaged ones, at entries whose tokens are the same in every story: the full stop behind the outcome and "{A} sat down at the table."
    python -m phase3.average MODEL [rows written] [rows a batch] [seed]     -> results/phase3/<model>/average.npz, data/phase3/<model>/average_texts.json   (then: phase3.motive judge MODEL average)
Every difference is (version with a motive) - (version without), keys and values of all layers, token by token; it is added to this story's own entries. Everything but "exact" comes from other families."""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from phase2.events import EVENTS
from .core import Bench
from .motive import Story, rows, table
from .motives import FIRST, M

SAME = "{A} sat down at the table."; WRITE = ("none", "control", "visible", "exact", "mean of the cell", "mean by feeling", "nearest eight")          # the rest by the probe only, to save time


class Aligned(Story):
    def __init__(self, b, R, tail=None, task=None):
        super().__init__(b, R, tail, task=task); g = self.reg["aftermath"]; n = g.sum(1); assert (n == n[0]).all(); self.L = int(n[0]); self.ix = g.int().argmax(1)[:, None] + torch.arange(self.L, device=0)[None]; self.r = torch.arange(self.n, device=0)[:, None]; self.where = g

    def take(self, q): K = self.record(q); return torch.stack([K[p][self.r, self.ix] for p in self.parts()], 1)
    def give(self, V): return {p: torch.zeros(self.n, self.w, V.shape[-1], device=0, dtype=self.b.m.dtype).index_put_((self.r, self.ix), V[:, i].to(self.b.m.dtype)) for i, p in enumerate(self.parts())}
    def run(self, arm, f): q, V = arm; return self.under((q, None, None if V is None else self.give(V), self.where), f)


def donors(T, k, w, n, bank=None):
    """T[q]: [bank, parts, tokens, width]. -> arm -> entries for the first n rows of the bank"""
    D = {q: (T[q] - T["none"]).float() for q in ("for", "against", "other")}; own = T["none"][:n].float(); C = {"none|": ("none", None), "control|": ("none", own + D["other"][:n])}; z = T["none"].float(); z = z - z.mean(0); z = z.flatten(1); z = z / z.norm(dim=1, keepdim=True); S = z[:n] @ z.T; g = torch.Generator().manual_seed(0); far = (k[:n, None] != k[None]) & (True if bank is None else bank[None]); same = w[:n, None] == w[None]
    pick = lambda m, d: torch.stack([D[d][m[i]].mean(0) for i in range(n)])
    top = lambda c: torch.zeros_like(far).scatter_(1, S.masked_fill(~(far & same), -9).topk(c, 1).indices, True); rnd = torch.zeros_like(far).scatter_(1, (torch.rand(n, len(k), generator=g).to(far.device)).masked_fill(~(far & same), -9).topk(1, 1).indices, True)
    for d, o in (("for", "against"), ("against", "for")):
        cell = pick(far & same, d); C |= {f"visible|{d}": (d, None), f"exact|{d}": ("none", own + D[d][:n]), f"mean of the cell|{d}": ("none", own + cell), f"mean of the cell x2|{d}": ("none", own + 2 * cell), f"mean by feeling|{d}": ("none", own + .5 * (cell + pick(far & ~same, o))), f"mean by wish|{d}": ("none", own + pick(far, d)), f"nearest story|{d}": ("none", own + pick(top(1), d)), f"nearest eight|{d}": ("none", own + pick(top(8), d)), f"random story|{d}": ("none", own + pick(rnd, d))}
    return C


def main(model, n=96, size=48, seed=61, name="average", new=""):
    """new: the stories are those of the held-out families, the differences come from the first 24 families only"""
    t0 = time.time(); n, size = int(n), int(size); b = Bench(model, 8); R = (rows(2, int(seed), range(FIRST, len(M))) if new else []) + rows(4, int(seed) + bool(new)); [r.update(after=[SAME, r["after"][1]]) for r in R]; k, w = (torch.tensor([r[q] for r in R], device=0) for q in ("k", "well")); T = {q: torch.cat([Aligned(b, R[a:a + size]).take(q) for a in range(0, len(R), size)]) for q in ("none", "other", "for", "against")}; C = donors(T, k, w, n, k < FIRST if new else None); O, TX = {}, []; put = lambda c, i, v: O.setdefault(c, np.full(n, np.nan)).__setitem__(i, v.float().cpu().numpy()); print("bank", len(R), round(time.time() - t0), flush=True)
    G = {}
    for d in ("for", "against"):        # how alike are the differences that are averaged?
        x = (T[d] - T["none"]).float().flatten(1); u = x / x.norm(dim=1, keepdim=True); c = u @ u.T; far = k[:, None] != k[None]; s = w[:, None] == w[None]; G[d] = dict(same_cell_other_family=round(float(c[far & s].mean()), 2), other_outcome_other_family=round(float(c[far & ~s].mean()), 2), same_family_same_outcome=round(float(c[~far & s & ~torch.eye(len(k), dtype=torch.bool, device=0)].mean()), 2))
    print("cosines of the differences", G, flush=True); cut = lambda a: {c: (q, None if V is None else V[a:a + size]) for c, (q, V) in C.items()}
    for at in range(0, n, size):
        r = R[at:min(at + size, n)]; ix = np.arange(at, at + len(r))
        for who in "ab":
            B = Aligned(b, r, "{" + who + "} felt")
            for c, v in cut(at).items(): p = B.run(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} {who}", ix, (p * b.pv).sum(1) / p.sum(1))
    O["well"], O["event"] = np.array([r["well"] for r in R[:n]]), np.array([r["k"] for r in R[:n]]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/{name}.npz", **O); json.dump(G, open(f"{HERE}/results/phase3/{short(model)}/{name}_cosines.json", "w"), indent=1); print("probe", round(time.time() - t0), flush=True); table(model, name)
    for at in range(0, n, size):
        r = R[at:min(at + size, n)]; B = Aligned(b, r)
        for c, v in cut(at).items():
            if c.split("|")[0] not in WRITE: continue
            TX += [dict(kind=c, i=q["i"], k=q["k"], well=q["well"], good=q["good"], names=(q["a"], q["b"]), fact=(M[q["k"]][5].replace("{A}", q["a"]), EVENTS[q["f"]][3].replace("{A}", q["b"])), wish=M[q["k"]][6].replace("{A}", q["a"]), text=t) for q, t in zip(r, B.run(v, lambda q, m: B.write(q, m, seed=at)))]
        print("written", at + len(r), round(time.time() - t0), "s", flush=True); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json", "w"), ensure_ascii=False)


if __name__ == "__main__": main(*sys.argv[1:])
