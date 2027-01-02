"""When is an edited memory read? The clean and the edited copy of the person's words both stand in the memory, at the same places; a mask says which of the two each written token may read.
This is an oracle to find the mechanism (a rule looks at the text while it is written), not yet a method: a method has to do the same with the key of a memory entry.
An edit gets e["gate"] = rule: (text so far, tokens written) -> True when the edited copy is to be seen."""
import re
import torch
from transformers.cache_utils import DynamicCache
from phase3.night.engine import TEMP, Prompts

FEELING = re.compile(r"(\bfe(lt|els?|elings?)\b|\b(sense|mix|mixture|wave|feelings?) of\b|\bemotions?\b|\b(filled|left|overwhelmed|overcome) (with|by|feeling)\b|\bwith an?\b|\bheart\b|\bmood\b)[^.;!?]{0,70}$", re.I)
GATES = dict(always=lambda t, n: True, never=lambda t, n: False, feeling=lambda t, n: bool(FEELING.search(t)), narrating=lambda t, n: not FEELING.search(t), late25=lambda t, n: n >= 25, early25=lambda t, n: n < 25)


class Gated(Prompts):
    @torch.inference_mode()
    def write(self, e=None, k=8, n=80, seed=0, clean=None, push=None, temp=TEMP, cut=None):
        if not (e and e.get("gate")): return super().write(e, k, n, seed, clean, push, temp, cut)
        rule = GATES[e["gate"]] if isinstance(e["gate"], str) else e["gate"]; on = (e["W"].abs().sum(-1) > 0)[:, :-1]; c = torch.nonzero(on.any(0))[:, 0]; lo_, hi = int(c[0]), int(c[-1]) + 1; A, B = self.fill(None), self.fill({q: v for q, v in e.items() if q != "gate"}); C = DynamicCache()
        for l, (x, y) in enumerate(zip(A.layers, B.layers)): C.update(torch.cat([x.keys, y.keys[:, :, lo_:hi]], 2).repeat_interleave(k, 0), torch.cat([x.values, y.values[:, :, lo_:hi]], 2).repeat_interleave(k, 0), l)
        N = self.n * k; w = self.w - 1; on = on.repeat_interleave(k, 0); old = self.mask[:, :-1].repeat_interleave(k, 0); m = torch.ones((N, 1), dtype=old.dtype, device=0); pos = self.len.repeat_interleave(k)[:, None] - 1; ids = self.x[:, -1:].repeat_interleave(k, 0); g = torch.Generator(device=0).manual_seed(seed); out, hs, used = [], [], []; done = torch.zeros(N, dtype=torch.bool, device=0); T = [[] for _ in range(N)]
        for t in range(n):
            see = torch.tensor([rule(self.b.tok.decode(x[-40:]), t) for x in T], device=0)[:, None]; M = torch.cat([torch.where(on & see, 0, old), (on & see)[:, lo_:hi].to(old.dtype), m], 1); h = self.b.m.model(ids, attention_mask=M, position_ids=pos, past_key_values=C, use_cache=True).last_hidden_state[:, -1]; hs.append(h); used.append(see[:, 0] & ~done)
            lo = self.b.m.lm_head(h).float() / temp; u = torch.rand(lo.shape, generator=g, device=0).clamp(1e-20, 1 - 1e-7); ids = (lo - torch.log(-torch.log(u))).argmax(-1)[:, None]; ids[done] = self.b.eos; out.append(ids); [x.append(y) for x, y in zip(T, ids[:, 0].tolist())]; done = done | (ids[:, 0] == self.b.eos); pos = pos + 1; m = torch.cat([m, m.new_ones(N, 1)], 1)
            if done.all(): break
        Y = torch.cat(out, 1); self.hq = torch.nn.functional.pad(torch.stack(hs, 1), (0, 0, 0, n - Y.shape[1])); self.part = float(torch.stack(used).float().mean()); self.k = k; return torch.nn.functional.pad(Y, (0, n - Y.shape[1]), value=self.b.eos)

    def states(self, e, Y, clean=None, push=None):
        """for a gated edit: the states kept while writing (Y: the first texts of every row, as the runner asks for them)"""
        if not (e and e.get("gate")): return super().states(e, Y, clean, push)
        q = Y.shape[0] // self.n; return self.hq.view(self.n, self.k, *self.hq.shape[1:])[:, :q].flatten(0, 1)
