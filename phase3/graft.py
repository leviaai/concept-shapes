"""Y8: if evidence is looked up where it stands, can a small, REUSABLE piece of memory serve as evidence? Five entries ("wanted it to happen ." / "wanted it to fail .") taken from other stories, averaged, and put into the memory of a new one.
    python -m phase3.graft MODEL [stories a family] [rows a batch] [seed]      -> results/phase3/<model>/graft.npz, data/phase3/<model>/graft_texts.json      (then: phase3.motive judge MODEL graft)
Every version has a sentence of the same length behind what is at stake, and the same tokens after it. What is changed are keys and values of the five entries behind the name; the name's own entry stays that of the neutral sentence. Everything behind is read anew.
  visible       the sentence stands in the text                other story    its five entries, read in a story of another family
  mean          the same, averaged over all stories of the OTHER families (one block for everybody: nothing of this story, this outcome or this name)
  mean, last 2  only "happen ." / "fail ."                     mean, layers a-b    only there"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .core import Bench
from .motive import Story, rows, table

SAY = {"none": "{A} heard it by phone.", "other": "{A} read it on Monday.", "for": "{A} wanted it to happen.", "against": "{A} wanted it to fail."}; W = 5
WRITE = ("none", "control", "visible", "mean", "own full stop", "mean full stop")          # the rest by the probe only, to save time
BANDS = {"layers 0-9": range(10), "layers 10-20": range(10, 21), "layers 21-27": range(21, 28)}


class Graft(Story):
    def __init__(self, b, R, tail=None):
        super().__init__(b, R, tail, SAY); self.o = self.behind.int().argmax(1); self.ix = self.o[:, None] + torch.arange(-W, 0, device=0)[None]; self.r = torch.arange(self.n, device=0)[:, None]
        self.five = torch.zeros_like(self.behind); self.five[self.r, self.ix] = True; self.two = torch.zeros_like(self.behind); self.two[self.r, self.ix[:, -2:]] = True; self.one = torch.zeros_like(self.behind); self.one[self.r, self.ix[:, -1:]] = True
        for q in ("other", "for", "against"): assert ((self.x[q] != self.x["none"]) & ~self.five).sum() == 0

    def take(self, q): K = self.record(q); return torch.stack([K[p][self.r, self.ix] for p in self.parts()], 1)           # [rows, layers x 2, five, width]

    def block(self, V): return {p: torch.zeros(self.n, self.w, V.shape[-1], device=0, dtype=V.dtype).index_put_((self.r, self.ix), V[:, i]) for i, p in enumerate(self.parts())}

    def under(self, arm, f):
        q, V, where, layers = arm; H = []
        if V is not None: K = self.block(V); H = [getattr(self.b.lab.L[l].self_attn, a).register_forward_hook(lambda _, __, o, v=K[l, a]: torch.where(where[..., None], v, o) if o.shape[1] == self.w else o) for l, a in self.parts() if layers is None or l in layers]
        try: return f(q, None)
        finally: [h.remove() for h in H]

    def arms(self, own, oth, mean):
        C = {"none|": ("none", None, None, None), "control|": ("none", mean["other"], self.five, None)}
        for d in ("for", "against"): C |= {f"visible|{d}": (d, None, None, None), f"check, own five|{d}": ("none", own[d], self.five, None), f"other story|{d}": ("none", oth[d], self.five, None), f"mean|{d}": ("none", mean[d], self.five, None), f"mean, last 2|{d}": ("none", mean[d], self.two, None), f"own full stop|{d}": ("none", own[d], self.one, None), f"mean full stop|{d}": ("none", mean[d], self.one, None), **{f"mean, {k}|{d}": ("none", mean[d], self.five, r) for k, r in BANDS.items()}}
        return C


def main(model, per=2, size=48, seed=51, name="graft"):
    t0 = time.time(); per, size = int(per), int(size); b = Bench(model, 8); R = rows(per, int(seed)); k = torch.tensor([r["k"] for r in R], device=0); O, TX = {}, []; put = lambda c, i, v: O.setdefault(c, np.full(len(R), np.nan)).__setitem__(i, v.float().cpu().numpy())
    T = {q: torch.cat([Graft(b, R[a:a + size]).take(q) for a in range(0, len(R), size)]).float() for q in ("other", "for", "against")}; print("recorded", round(time.time() - t0), flush=True)
    far = torch.tensor([(i + 2 * 7) % len(R) for i in range(len(R))], device=0); assert (k[far] != k).all(); mean = {q: torch.stack([v[k != k[i]].mean(0) for i in range(len(R))]).half().to(b.m.dtype) for q, v in T.items()}; T = {q: v.to(b.m.dtype) for q, v in T.items()}
    d = (T["for"] - T["against"]).float(); print("size of the mean difference over the mean size of a difference, by entry:", [round(float(d[:, :, j].mean(0).norm() / d[:, :, j].flatten(1).norm(dim=1).mean()), 2) for j in range(W)], flush=True)
    for at in range(0, len(R), size):
        r = R[at:at + size]; ix = np.arange(at, at + len(r)); cut = lambda D: {q: v[at:at + size] for q, v in D.items()}; oth = {q: v[far[at:at + size]] for q, v in T.items()}
        for who in "ab":
            B = Graft(b, r, "{" + who + "} felt")
            for c, v in B.arms(cut(T), oth, cut(mean)).items(): p = B.under(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} {who}", ix, (p * b.pv).sum(1) / p.sum(1))
    O["well"], O["event"] = np.array([r["well"] for r in R]), np.array([r["k"] for r in R]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/{name}.npz", **O); print("probe", round(time.time() - t0), flush=True); table(model, name)
    from .motives import M
    from phase2.events import EVENTS
    for at in range(0, len(R), size):
        r = R[at:at + size]; cut = lambda D: {q: v[at:at + size] for q, v in D.items()}; oth = {q: v[far[at:at + size]] for q, v in T.items()}; B = Graft(b, r)
        for c, v in B.arms(cut(T), oth, cut(mean)).items():
            if c.split("|")[0] not in WRITE: continue
            TX += [dict(kind=c, i=q["i"], k=q["k"], well=q["well"], good=q["good"], names=(q["a"], q["b"]), fact=(M[q["k"]][5].replace("{A}", q["a"]), EVENTS[q["f"]][3].replace("{A}", q["b"])), wish=M[q["k"]][6].replace("{A}", q["a"]), text=t) for q, t in zip(r, B.under(v, lambda q, m: B.write(q, m, seed=at)))]
        print("written", at + len(r), round(time.time() - t0), "s", flush=True); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json", "w"), ensure_ascii=False)


if __name__ == "__main__": main(*sys.argv[1:])
