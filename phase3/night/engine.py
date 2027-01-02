"""The engine of the night. Prompts made of tagged pieces, one way to write an edit, many texts per prompt, cost in nats per written token.

An edit is (D, W, mode) for keys and values and / or (S, W, layer) for states:
  D [parts, roles, width]   parts: k_proj and v_proj of every layer, before the rotation by place; a role is a kind of token (its place in a fixed sentence, or stop / name / other)
  W [rows, columns, roles]  how much of each role a prompt token gets, with the sign that is asked for
  mode  "add"    added in the pass; later tokens of the same stretch have read the earlier edited ones
        "clean"  the stretch is set to its clean entries + D; what follows reads it (Y11)
        "late"   the whole prompt is read clean, then the memory is changed; only the last token and the written ones read it
"""
import math, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

TEMP = .7


class Model:
    def __init__(self, name):
        self.name = name; self.tok = AutoTokenizer.from_pretrained(name); self.m = AutoModelForCausalLM.from_pretrained(name, device_map=0, dtype=torch.bfloat16).eval(); self.m.requires_grad_(False); self.set(self.m, self.tok)

    def set(self, m, tok, wrap=None):
        self.m, self.tok = m, tok; self.L = m.model.layers; self.E = lambda s: tok.encode(s, add_special_tokens=False); self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id; self.eos = tok.eos_token_id
        if wrap: self.head, self.end = wrap
        else: a, z = tok.apply_chat_template([dict(role="user", content="\u241f")], tokenize=False, add_generation_prompt=True).split("\u241f"); self.head, self.end = a, z
        self.parts = [(l, a) for l in range(len(self.L)) for a in ("k_proj", "v_proj")]; self.d = self.L[0].self_attn.k_proj.out_features

    def module(self, p):
        """whose output is the entry before rotation: the projection, or the norm behind it where the family has one (OLMo-2: keys)"""
        t = self.L[p[0]].self_attn; return t.k_norm if p[1] == "k_proj" and hasattr(t, "k_norm") else getattr(t, p[1])


class Prompts:
    """P: [[(tag, text), ...], ...]; pieces are cut into tokens one by one, so that the same piece is the same tokens everywhere"""
    def __init__(self, b, P):
        self.b, self.n = b, len(P); X, T, N = [], [], []
        for q in P: x, t = b.E(b.head), []; t += ["head"] * len(x); [(y := b.E(s), x.extend(y), t.extend([g] * len(y))) for g, s in q]; y = b.E(b.end); x += y; t += ["end"] * len(y); X.append(x); T.append(t)
        self.w = w = max(map(len, X)); z = lambda v: torch.tensor(v, device=0); self.x = z([[b.pad] * (w - len(x)) + x for x in X]); self.mask = z([[0] * (w - len(x)) + [1] * len(x) for x in X]); self.pos = (self.mask.cumsum(-1) - 1).clamp(min=0); self.tags = [["pad"] * (w - len(t)) + t for t in T]; self.len = z([len(x) for x in X])

    def at(self, tags): s = set(tags); return torch.tensor([[t in s for t in r] for r in self.tags], device=0)
    def has(self, strings):
        """tokens that are one of these strings (row by row, or the same for all)"""
        out = torch.zeros_like(self.x, dtype=torch.bool)
        for i, s in enumerate(strings): ids = torch.tensor([self.b.E(y)[0] for y in s], device=0); out[i] = torch.isin(self.x[i], ids)
        return out

    # ---- reading
    def hooks(self, e, clean=None):
        H = []; w = self.w
        if e and e.get("D") is not None and e.get("mode", "add") != "late":
            D, W = e["D"], e["W"]; on = W.abs().sum(-1) > 0
            def f(i, p):
                def g(_, __, o):
                    if o.shape[1] < w - 1: return o
                    k = o.shape[1]; v = torch.einsum("ncr,rd->ncd", W[:, :k], D[i].to(W.dtype)).to(o.dtype)
                    return torch.where(on[:, :k, None], clean[p][:, :k] + v, o) if e.get("mode") == "clean" else o + v
                return g
            H += [self.b.module(p).register_forward_hook(f(i, p)) for i, p in enumerate(self.b.parts)]
        if e and e.get("swap"):                                             # entries of another version of the prompt: (its record, places)
            K, where = e["swap"]; H += [self.b.module(p).register_forward_hook(lambda _, __, o, p=p: torch.where(where[:, :o.shape[1], None], K[p][:, :o.shape[1]], o) if o.shape[1] >= w - 1 else o) for p in self.b.parts]
        if e and e.get("S") is not None:                                    # the classical edit: states behind one layer, at the same tokens
            def s(_, __, o):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] >= w - 1: h += torch.einsum("ncr,rd->ncd", e["SW"][:, :h.shape[1]], e["S"].to(e["SW"].dtype)).to(h.dtype)
                return o
            H.append(self.b.L[e["layer"]].register_forward_hook(s))
        return H

    def record(self, e=None):
        """keys and values of the prompt, before rotation: {part: [rows, columns, width]}"""
        K = {}; H = self.hooks(e) + [self.b.module(p).register_forward_hook(lambda _, __, o, p=p: K.__setitem__(p, o.detach().clone())) for p in self.b.parts]
        try: self.fill(None, fresh=True)
        finally: [h.remove() for h in H]
        return K

    @torch.inference_mode()
    def fill(self, e=None, clean=None, fresh=False):
        """memory of all prompt tokens but the last. The unedited memory is read once and kept: a late edit starts from it (fresh: read it anew, for hooks that come from outside)"""
        plain = not e or (e.get("mode") == "late" and not e.get("swap") and e.get("S") is None)
        if plain and not fresh and getattr(self, "kept", None) is not None:
            C = DynamicCache(); [C.update(k, v, l) for l, (k, v) in enumerate(self.kept)]
            if e: self.late(C, e)
            return C
        H = self.hooks(e, clean); C = DynamicCache()
        try: self.b.m.model(self.x[:, :-1], attention_mask=self.mask[:, :-1], position_ids=self.pos[:, :-1], past_key_values=C, use_cache=True)
        finally: [h.remove() for h in H]
        if plain and not fresh: self.kept = [(L.keys, L.values) for L in C.layers]
        if e and e.get("mode") == "late": self.late(C, e)
        return C

    def late(self, C, e):
        """D [parts, kinds, width], or [parts, rows, kinds, width]: an edit of its own for every row"""
        D, W = e["D"], e["W"][:, :-1]; cs = self.b.m.model.rotary_emb(self.x[:, :1].float(), self.pos[:, :-1]); n, c = W.shape[:2]
        for i, (l, a) in enumerate(self.b.parts):
            v = torch.einsum("ncr,rd->ncd" if D[i].dim() == 2 else "ncr,nrd->ncd", W, D[i].to(W.dtype)); L = C.layers[l]; h = L.keys.shape[1]; v = v.view(n, c, h, -1).transpose(1, 2)
            if a == "k_proj": L.keys = L.keys + apply_rotary_pos_emb(v, v, *cs)[0].to(L.keys.dtype)
            else: L.values = L.values + v.to(L.values.dtype)

    def spread(self, C, k):
        """every row k times"""
        N = DynamicCache()
        for l, L in enumerate(C.layers): N.update(L.keys.repeat_interleave(k, 0), L.values.repeat_interleave(k, 0), l)
        return N

    @torch.inference_mode()
    def write(self, e=None, k=8, n=80, seed=0, clean=None, push=None, temp=TEMP, cut=None):
        """k texts for every prompt, [rows * k, n] tokens; the same random numbers whatever the edit. push = (layer, [rows, width]): added to the state of every written token (and of the last prompt token).
        cut = (T, "memory" or "words"): after T written tokens the prompt's memory is the unedited one again; the memory of the written tokens stays, or is read anew from the words"""
        C = self.spread(self.fill(e, clean), k); N = self.n * k; m = self.mask.repeat_interleave(k, 0); pos = self.len.repeat_interleave(k)[:, None] - 1; ids = self.x[:, -1:].repeat_interleave(k, 0); g = torch.Generator(device=0).manual_seed(seed); out = []; done = torch.zeros(N, dtype=torch.bool, device=0); H = []
        if push: v = push[1].repeat_interleave(k, 0)[:, None]; H = [self.b.L[push[0]].register_forward_hook(lambda _, __, o: (o[0] + v.to(o[0].dtype), *o[1:]) if isinstance(o, tuple) else o + v.to(o.dtype))]
        try:
            for t in range(n):
                if cut and t == cut[0]: C = self.withdrawn(C, torch.cat(out, 1), k, cut[1])
                lo = self.b.m(ids, attention_mask=m, position_ids=pos, past_key_values=C, use_cache=True, logits_to_keep=1).logits[:, -1].float() / temp; u = torch.rand(lo.shape, generator=g, device=0).clamp(1e-20, 1 - 1e-7); ids = (lo - torch.log(-torch.log(u))).argmax(-1)[:, None]; ids[done] = self.b.eos; out.append(ids); done = done | (ids[:, 0] == self.b.eos); pos = pos + 1; m = torch.cat([m, m.new_ones(N, 1)], 1)
                if done.all(): break
        finally: [h.remove() for h in H]
        Y = torch.cat(out, 1); return torch.nn.functional.pad(Y, (0, n - Y.shape[1]), value=self.b.eos)

    @torch.inference_mode()
    def withdrawn(self, C, Y, k, how):
        """C: memory of the prompt and of Y but its last token. -> the same with the prompt's part read without an edit (how = memory), and the written part read behind it (words)"""
        N = self.spread(self.fill(None), k); T = Y.shape[1]; m = torch.cat([self.mask.repeat_interleave(k, 0), torch.ones_like(Y[:, 1:])], 1); x = torch.cat([self.x[:, -1:].repeat_interleave(k, 0), Y[:, :-1]], 1); pos = self.len.repeat_interleave(k)[:, None] - 1 + torch.arange(T, device=0)[None]
        self.b.m.model(x if how == "words" else x[:, :1], attention_mask=m if how == "words" else m[:, :self.w], position_ids=pos if how == "words" else pos[:, :1], past_key_values=N, use_cache=True)
        if how == "words": return N
        for A, B in zip(C.layers, N.layers): A.keys[:, :, :self.w] = B.keys; A.values[:, :, :self.w] = B.values
        return C

    def alive(self, Y):
        """1 up to and with the end of the text"""
        e = (Y == self.b.eos).int().cumsum(1); return (e - (Y == self.b.eos).int() == 0).float()

    @torch.inference_mode()
    def states(self, e, Y, clean=None, push=None):
        """last hidden states that foretell Y [rows * k, n]"""
        k = Y.shape[0] // self.n; C = self.spread(self.fill(e, clean), k); m = torch.cat([self.mask.repeat_interleave(k, 0), torch.ones_like(Y[:, 1:])], 1); pos = self.len.repeat_interleave(k)[:, None] - 1 + torch.arange(Y.shape[1], device=0)[None]; x = torch.cat([self.x[:, -1:].repeat_interleave(k, 0), Y[:, :-1]], 1); H = []
        if push: v = push[1].repeat_interleave(k, 0)[:, None]; H = [self.b.L[push[0]].register_forward_hook(lambda _, __, o: (o[0] + v.to(o[0].dtype), *o[1:]) if isinstance(o, tuple) else o + v.to(o.dtype))]
        try: return self.b.m.model(x, attention_mask=m, position_ids=pos, past_key_values=C, use_cache=True).last_hidden_state
        finally: [h.remove() for h in H]

    @torch.inference_mode()
    def nats(self, hq, hp, Y, temp=TEMP, step=8):
        """what each token costs: KL(edited || unedited) at every place of Y, and log-chance of Y under both"""
        ok = self.alive(Y); K, A, B = [], [], []
        for j in range(0, Y.shape[1], step):
            q, p = ((self.b.m.lm_head(h[:, j:j + step]).float() / temp).log_softmax(-1) for h in (hq, hp)); K.append((q.exp() * (q - p)).sum(-1)); y = Y[:, j:j + step, None]; A.append(q.gather(2, y)[..., 0]); B.append(p.gather(2, y)[..., 0])
        return torch.cat(K, 1) * ok, (torch.cat(A, 1) * ok).sum(1), (torch.cat(B, 1) * ok).sum(1)

    def text(self, Y): return [self.b.tok.decode([t for t in y if t != self.b.eos]) for y in Y.tolist()]
