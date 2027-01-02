"""Interpretation as memory of its own: the prompt is read clean and stays so, and the entries of one more sentence are put beside it. The sentence was read in a second copy of the prompt; it is not in the text, and nothing of the prompt has read it.
e["extra"] = (Prompts that hold the sentence, its tag); may stand beside an edit D."""
import torch
from transformers.cache_utils import DynamicCache
from .keygate import Keyed


class Extra(Keyed):
    @torch.inference_mode()
    def longer(self, e):
        Q, tag = e["extra"]; rest = {k: v for k, v in e.items() if k != "extra"}; C = super().fill(rest if rest.get("D") is not None else None); K = Q.fill(None); on = Q.at((tag,))[:, :-1]; m = int(on.sum(1).max()); ix = torch.zeros((self.n, m), dtype=torch.long, device=0); wide = torch.zeros((self.n, m), dtype=self.mask.dtype, device=0)
        for i in range(self.n): c = torch.nonzero(on[i])[:, 0]; ix[i, :len(c)] = c; wide[i, :len(c)] = 1
        N = DynamicCache(); g = lambda x: x.gather(2, ix[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3])); [N.update(torch.cat([A.keys, g(B.keys)], 2), torch.cat([A.values, g(B.values)], 2), l) for l, (A, B) in enumerate(zip(C.layers, K.layers))]; self.wide = wide; return N

    def among(self, e, f):
        C = self.longer(e); keep = self.mask
        try: self.mask = torch.cat([keep[:, :-1], self.wide, keep[:, -1:]], 1); self.fill = lambda *_, **__: C; return f()
        finally: self.mask = keep; self.__dict__.pop("fill", None)

    def write(self, e=None, k=8, n=80, seed=0, **more):
        return self.among(e, lambda: super(Extra, self).write({}, k, n, seed, **more)) if e and "extra" in e else super().write(e, k, n, seed, **more)

    def states(self, e, Y, **more):
        return self.among(e, lambda: super(Extra, self).states({}, Y, **more)) if e and "extra" in e else super().states(e, Y, **more)
