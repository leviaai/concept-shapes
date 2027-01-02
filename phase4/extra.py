"""Interpretation as memory of its own: the prompt is read clean and stays so, and the entries of one more sentence are put beside it. The sentence was read in a second copy of the prompt; it is not in the text, and nothing of the prompt has read it.
e["extra"] = (Prompts that hold the sentence, its tag[, the places in this prompt behind which it is to stand]); may stand beside an edit D."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from .gate import Gated
from .keygate import Keyed


class Extra(Keyed):
    @torch.inference_mode()
    def longer(self, e):
        Q, tag, *to = e["extra"]; rest = {k: v for k, v in e.items() if k != "extra"}; C = super().fill(rest if rest.get("D") is not None else None); K = Q.fill(None); on = Q.at((tag,))[:, :-1]; m = int(on.sum(1).max()); ix = torch.zeros((self.n, m), dtype=torch.long, device=0); wide = torch.zeros((self.n, m), dtype=self.mask.dtype, device=0)
        for i in range(self.n): c = torch.nonzero(on[i])[:, 0]; ix[i, :len(c)] = c; wide[i, :len(c)] = 1
        if to:                                                               # the sentence was read elsewhere: its keys are turned to the place behind the last token of `to` [rows, columns]
            a = (self.pos * to[0].to(self.pos.dtype)).max(1).values + 1; d = (a - Q.pos[:, :-1].gather(1, ix[:, :1])[:, 0])[:, None].expand(-1, m); cs = self.b.m.model.rotary_emb(self.x[:, :1].float(), d)
            turn = lambda k: apply_rotary_pos_emb(k.float(), k.float(), *cs)[0].to(k.dtype)
        else: turn = lambda k: k
        N = DynamicCache(); g = lambda x: x.gather(2, ix[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3])); [N.update(torch.cat([A.keys, turn(g(B.keys))], 2), torch.cat([A.values, g(B.values)], 2), l) for l, (A, B) in enumerate(zip(C.layers, K.layers))]; self.wide = wide; Q.kept = None; return N          # only the sentence is kept of the other prompt: many arms, one card

    def among(self, e, f):
        C = self.longer(e); keep = self.mask
        try: self.mask = torch.cat([keep[:, :-1], self.wide, keep[:, -1:]], 1); self.fill = lambda *_, **__: C; return f()
        finally: self.mask = keep; self.__dict__.pop("fill", None)

    def write(self, e=None, k=8, n=80, seed=0, **more):
        return self.among(e, lambda: super(Extra, self).write({}, k, n, seed, **more)) if e and "extra" in e else super().write(e, k, n, seed, **more)

    def states(self, e, Y, **more):
        return self.among(e, lambda: super(Extra, self).states({}, Y, **more)) if e and "extra" in e else super().states(e, Y, **more)


class GatedExtra(Gated, Extra):
    """the sentence is put into the memory when the gate opens (gate "told": once, when the first written sentence is finished); an edit D beside it comes in at the same moment"""
    def parts(self, e):
        if "reread" in e:                                                    # control: behind the gate the whole prompt is another one (the sentence openly in its text, everything behind it has read it)
            Q = e["reread"]; C = Q.fill(None); self.jump = (Q.len - self.len)[:, None]; Q.kept = None; return [(x.keys, x.values) for x in self.fill(None).layers], [(x.keys, x.values) for x in C.layers], self.mask[:, :-1] > 0, Q.mask[:, :-1] > 0
        if "extra" not in e: return super().parts(e)
        w = self.w - 1; C = self.longer(dict(extra=e["extra"])); real = self.wide > 0; S = [(x.keys[:, :, w:], x.values[:, :, w:]) for x in C.layers]
        if e.get("D") is None: return [(x.keys, x.values) for x in self.fill(None).layers], S, torch.zeros_like(self.mask[:, :-1], dtype=torch.bool), real
        A, B, hide, on = super().parts({q: v for q, v in e.items() if q != "extra"}); return A, [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(B, S)], hide, torch.cat([on, real], 1)
