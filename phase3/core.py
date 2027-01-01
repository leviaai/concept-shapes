"""Shared by phase 3: two-person texts in which one feeling word can be exchanged, runs with memories (key-value caches) taken apart and put together, probes.
Places: every row is padded on the left to the same width w. Columns [0, w) are the prompt, column w + t is written token t."""
import random
import torch
from transformers.cache_utils import DynamicCache
from phase2.emotion import LAYERS, Words
from phase2.locate import NEW
from phase2.persist import MIDDLE, OPEN, PAIR, REST, TASK

SRC, PUSH = LAYERS[2], LAYERS[4]        # layer of the one write to the source, layer of the push: as in P9
TEMP = .7


class Bench:
    def __init__(self, model, n=192, seed=11):
        self.w = Words(model, n=8); self.lab = self.w.lab; self.m = self.lab.m; self.tok = self.lab.tok; self.E = lambda s: self.tok.encode(s, add_special_tokens=False)
        W, c = self.w.W, self.w.c[:, 0]; self.hot = [i for i in range(len(W)) if c[i] > 1.5]; self.cold = [i for i in range(len(W)) if c[i] < -1.5]
        M = self.w.M; self.M = M[:, 2].float(); self.D = (M[self.hot, 4].mean(0) - M[self.cold, 4].mean(0)).float()       # mean states at SRC; the push of P9
        one = [(self.E(" " + x)[0], float(v)) for x, v in zip(W, c) if len(self.E(" " + x)) == 1]; self.pid = torch.tensor([a for a, _ in one], device=0); self.pv = torch.tensor([b for _, b in one], device=0)
        g = random.Random(seed); self.R = []
        for i in range(n):
            a, b = g.sample(NEW, 2); lo, hi = PAIR[i % 8]; up = i // 8 % 2 == 0; s, t = (lo, hi) if up else (hi, lo); same = g.choice([p[0 if up else 1] for p in PAIR if p != PAIR[i % 8]]); v = W[g.choice(self.hot if g.random() < .5 else self.cold)]; k = i // 16 % 3
            self.R.append(dict(i=i, a=a, b=b, s=s, t=t, same=same, v=v, k=k, way=1 if up else -1))

    def prompt(self, r, word, task):
        """-> tokens, place of the feeling word"""
        x = self.E(self.lab.head + OPEN[r["k"]].format(a=r["a"], b=r["b"])) + self.E(" " + word); p = len(x) - 1
        return x + self.E(MIDDLE[r["k"]].format(b=r["b"])) + self.E(" " + r["v"]) + self.E(REST[r["k"]]) + self.E("\n\n" + TASK[task] + self.lab.end), p


class Batch:
    """the same rows under every condition: clean, word (the other word), same (a word of the same side)"""
    def __init__(self, b, rows, task, **more):
        self.b, self.rows = b, rows; X = {k: [b.prompt(r, r[q], task) for r in rows] for k, q in (("clean", "s"), ("word", "t"), ("same", "same"), *more.items())}; n = [len(x) for x, _ in X["clean"]]; self.w = w = max(n); self.n = len(rows); h = len(b.E(b.lab.head))
        for k in X: assert [len(x) for x, _ in X[k]] == n
        self.x = {k: torch.tensor([[b.tok.pad_token_id] * (w - len(x)) + x for x, _ in X[k]], device=0) for k in X}; self.mask = torch.tensor([[0] * (w - a) + [1] * a for a in n], device=0)
        self.p = torch.tensor([w - a + p for a, (_, p) in zip(n, X["clean"])], device=0); self.gone = self.mask.clone()                      # gone: nothing of the prompt but the system line can be read
        for j, a in enumerate(n): self.gone[j, w - a + h:] = 0
        self.row = torch.arange(self.n, device=0); self.way = torch.tensor([float(r["way"]) for r in rows], device=0); self.new = torch.stack([b.M[b.w.W.index(r["t"])] for r in rows])

    def tile(self, k):
        """the same rows k times under each other: several conditions in one pass"""
        import copy
        B = copy.copy(self); B.rows = self.rows * k; B.n = self.n * k
        for a in ("mask", "gone", "p", "way", "new"): setattr(B, a, getattr(self, a).repeat(k, *[1] * (getattr(self, a).dim() - 1)))
        B.x = {q: v.repeat(k, 1) for q, v in self.x.items()}; B.row = torch.arange(B.n, device=0); return B

    def seen(self, gone): return torch.where(gone[:, None], self.gone, self.mask) if torch.is_tensor(gone) else self.gone if gone else self.mask

    def positions(self, upto): m = torch.cat([self.mask, self.mask.new_ones(self.n, upto - self.w)], 1); return (m.cumsum(-1) - 1).clamp(min=0)

    def hooks(self, source=False, push=None):
        """source: the word's state is written once. push: f(h, first column) -> amount to add [n, columns] in units of the push, signed by the side asked for"""
        H = []
        def s(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] >= self.w: h[self.row, self.p] = self.new.to(h.dtype)
            return o
        def g(_, __, o): h = o[0] if isinstance(o, tuple) else o; u = push(h.shape[1]); h += (u[..., None] * self.way[:, None, None] * self.b.D).to(h.dtype); return o
        if source: H.append(self.b.lab.L[SRC].register_forward_hook(s))
        if push: H.append(self.b.lab.L[PUSH].register_forward_hook(g))
        return H

    @torch.inference_mode()
    def memory(self, prompt, Y, source=False, push=0.):
        """memory of the prompt and of the written tokens Y [n, T], read in one pass; push: on the written tokens"""
        x = torch.cat([self.x[prompt], Y], 1); m = torch.cat([self.mask, torch.ones_like(Y)], 1); u = torch.zeros(self.n, x.shape[1], device=0); u[:, self.w:] = push; H = self.hooks(source, (lambda _: u) if push else None)
        try: c = self.b.m(x, attention_mask=m, position_ids=self.positions(x.shape[1]), use_cache=True, logits_to_keep=1).past_key_values
        finally: [h.remove() for h in H]
        return [(l.keys, l.values) for l in c.layers]

    def join(self, parts, T):
        """memory for writing token T + 1, conditions stacked along the rows. parts: [(P, G, word)]: prompt from P, written tokens 1 ... T - 1 from G (token T is read anew, so no old prediction is used); word = (Q, where): the prompt's entries `where` come from Q instead"""
        w = self.w; C = DynamicCache()
        for l in range(len(parts[0][0])):
            K = []
            for j in (0, 1):
                z = []
                for P, G, word in parts:
                    a = P[l][j][:, :, :w]
                    if word: a = torch.where(word[1][:, None, :, None], word[0][l][j][:, :, :w], a)
                    z.append(torch.cat([a, G[l][j][:, :, w:w + T - 1]], 2))
                K.append(torch.cat(z))
            C.update(*K, l)
        return C

    @torch.inference_mode()
    def read(self, C, T, Z, gone=False, mz=None, keep=0):
        """log-probabilities after each of the tokens Z [n, k] that follow the memory C; Z starts with written token T"""
        k = Z.shape[1]; m = torch.cat([self.seen(gone), self.mask.new_ones(self.n, T - 1), torch.ones_like(Z) if mz is None else mz], 1); pos = (torch.cat([self.mask, m[:, self.w:]], 1).cumsum(-1) - 1).clamp(min=0)[:, -k:]
        return self.b.m(Z, attention_mask=m, position_ids=pos, past_key_values=C, use_cache=True, logits_to_keep=keep).logits

    def cloze(self, C, T, last, who="a", gone=False):
        """the text is cut, '{name} felt' is set behind it: mean human valence (centre 0) of the feeling word that the model would write next"""
        q = [self.b.E(PROBE.format(r[who])) for r in self.rows]; k = max(map(len, q)); z = torch.full((self.n, 1 + k), self.b.tok.pad_token_id, device=0); mz = torch.zeros_like(z)
        for j, t in enumerate(q): z[j, k - len(t)] = last[j]; z[j, k - len(t) + 1:] = torch.tensor(t, device=0); mz[j, k - len(t):] = 1
        p = self.read(C, T, z, gone, mz, 1)[:, -1].float().softmax(-1)[:, self.b.pid]; return (p * self.b.pv).sum(1) / p.sum(1), p.sum(1)

    @torch.inference_mode()
    def write(self, n, prompt="clean", source=False, push=None, C=None, T=0, last=None, gone=False, seed=0, same=1):
        """n tokens at TEMP, the same random numbers for every condition (same: how many conditions are stacked). From the prompt, or on from a memory C and the written token T. push(t): strength at written token t (0: the last token of the prompt), for texts written from the prompt"""
        t = [0]; u = (lambda k: torch.cat([torch.zeros(self.n, k - 1, device=0), torch.full((self.n, 1), float(push(t[0])), device=0)], 1)) if push else None; H = self.hooks(source, u); g = torch.Generator(device=0).manual_seed(seed); out = []; m = torch.cat([self.seen(gone), self.mask.new_ones(self.n, max(T - 1, 0))], 1); full = torch.cat([self.mask, m[:, self.w:]], 1)
        if C is None: ids = self.x[prompt]; C = DynamicCache(); m, full = self.mask, self.mask
        else: ids = last[:, None]; m, full = (torch.cat([q, q.new_ones(self.n, 1)], 1) for q in (m, full))
        try:
            for _ in range(n):
                pos = (full.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]; r = self.b.m(ids, attention_mask=m, position_ids=pos, past_key_values=C, use_cache=True, logits_to_keep=1); lo = r.logits[:, -1].float() / TEMP; e = -torch.log(-torch.log(torch.rand((self.n // same, lo.shape[1]), generator=g, device=0).repeat(same, 1).clamp(1e-20, 1 - 1e-7))); ids = (lo + e).argmax(-1)[:, None]; out.append(ids); t[0] += 1; m, full = (torch.cat([q, q.new_ones(self.n, 1)], 1) for q in (m, full))
        finally: [h.remove() for h in H]
        return torch.cat(out, 1)

    def length(self, Y):
        """tokens before the text ends"""
        e = torch.zeros_like(Y, dtype=torch.bool)
        for s in (self.b.tok.eos_token_id, self.b.tok.pad_token_id): e |= Y == s
        return torch.where(e.any(1), e.int().argmax(1), torch.full((self.n,), Y.shape[1], device=0))

    def text(self, y, k): return self.b.tok.decode(y[:k].tolist())


PROBE = "\n\n{} felt"
