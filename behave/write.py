"""The loop that writes: one token at a time, many rows at once, each with its own controller. Detector, degree reader and writer are three separate things that only meet here.

Per written token, in this order, inside the forward pass:
  detector   mean state of the current sentence so far (layer `gate_layer`) -> relevance; opens or not
  reader     mean state of everything written so far (layer `read_layer`) -> degree
  writer     adds strength * D to the state behind layer `layer`. Detector and reader sit at or before that layer, so they see the text as it stands and never the edit itself
The edit changes the NEXT token only; nothing looks ahead. The request is never edited, and the first token of the answer is written before any edit."""
import math
import numpy as np, torch
from .control import Resets

BINS = (1, 2, 3, 5, 9, 17)          # first length of each bin of the detector's thresholds


class Gate:
    """score(h) -> number; limits: one threshold, or one per length bin of BINS. hold: a sentence with fewer tokens than that says too little, so the whole answer so far decides"""
    def __init__(self, score, limits, hold=0): self.score, self.limits, self.hold = score, torch.as_tensor(limits, dtype=torch.float32).flatten(), hold; self.bins = torch.tensor(BINS)
    def __call__(self, mean, n, whole=None, total=None):
        if self.hold and whole is not None: young = (n < self.hold) & (total > n); mean = torch.where(young[:, None], whole, mean); n = torch.where(young, total, n)
        t = self.limits.to(mean.device); k = (torch.bucketize(n, self.bins.to(mean.device).float(), right=True) - 1).clamp(min=0) if len(t) > 1 else torch.zeros(len(n), dtype=torch.long, device=mean.device); return self.score(mean).float() - t[k]


def pick(logits, u, temperature=.7, top_p=.9):
    """u [n] in (0, 1): the same numbers for every method, so that two methods differ only where their probabilities do"""
    if temperature == 0: return logits.argmax(-1)
    p, ix = (logits.float() / temperature).softmax(-1).topk(min(256, logits.shape[-1])); p = p * (p.cumsum(-1) - p < top_p); c = p.cumsum(-1); return ix.gather(1, (c < (u * c[:, -1])[:, None]).sum(-1, keepdim=True).clamp(max=p.shape[1] - 1))[:, 0]


def noise(keys, n):
    """one row of uniform numbers per (source, seed)"""
    import hashlib
    return torch.tensor(np.stack([np.random.default_rng(int(hashlib.sha256(str(k).encode()).hexdigest()[:12], 16)).random(n) for k in keys]), dtype=torch.float32)


@torch.inference_mode()
def write(model, layers, tok, X, keys, *, layer=None, D=None, gate=None, read=None, control=None, mode=None, mask=None, gate_layer=None, read_layer=None, n=130, temperature=.7, eos=None, cache=True, trace=False):
    """X: requests (token ids). D [width]. control: Controller or None (nothing is touched). mode [n rows]: 0 gate decides, 1 always open, 2 `mask` [rows, n] decides (random or frozen)
    -> tokens per row, and per row what happened: strengths, readings, openings"""
    R = len(X); dev = next(model.parameters()).device; eos = {tok.eos_token_id} if eos is None else set(eos); w = max(map(len, X)); x = torch.full((R, w), tok.pad_token_id); m = torch.zeros_like(x)
    for i, t in enumerate(X): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
    x, m = x.to(dev), m.to(dev); U = noise(keys, n).to(dev); now = dict(step=-1); log = []; mode = torch.zeros(R, dtype=torch.long, device=dev) if mode is None else torch.as_tensor(mode, device=dev); gl, rl = (layer if v is None else v for v in (gate_layer, read_layer)); S = {}
    if layer is not None and max(gl, rl) > layer: raise ValueError("detector and reader have to sit at or before the writer")

    def see(l):
        def hook(_, __, o):
            h = o[0] if isinstance(o, tuple) else o; now[l] = h[:, -1].float()          # the newest token alone, with or without a cache
            if l == layer: return act(o, h)
            return o
        return hook

    def act(o, h):
        t = now["step"]
        if t < 1: return o if cache else replay(o, h)
        if t == 1: S.update(s=torch.zeros_like(now[gl]).double(), g=torch.zeros_like(now[gl]).double(), sn=torch.zeros(R, device=dev), a=torch.zeros_like(now[rl]).double(), an=torch.zeros(R, device=dev))
        new = now["new"]; S["s"][new] = 0; S["sn"][new] = 0; S["s"] += now[gl]; S["g"] += now[gl]; S["sn"] += 1; S["a"] += now[rl]; S["an"] += 1; live = ~now["done"]
        rel = gate((S["s"] / S["sn"][:, None]).float(), S["sn"], (S["g"] / S["an"][:, None]).float(), S["an"]) if gate else torch.ones(R, device=dev); y = read((S["a"] / S["an"][:, None]).float()) if read else torch.full((R,), math.nan, device=dev); op = rel > 0
        if mask is not None: op = torch.where(mode == 2, mask[:, t - 1].to(dev), op)
        op = torch.where(mode == 1, torch.ones_like(op), op) & live; rel = torch.where(mode == 0, rel, torch.full_like(rel, 9.)); u = control.step(y, S["an"], torch.where(live, rel, torch.full_like(rel, -1e4)), op) * live if control else torch.zeros(R, device=dev); log.append((u, y, op)); now["u"] = u
        if not cache: return replay(o, h)
        on = u != 0
        if on.any(): h[on, -1] = (h[on, -1].float() + u[on, None] * D).to(h.dtype)
        return o

    def replay(o, h):          # without a cache every earlier edit has to be made again
        for j, (u, _, _) in enumerate(log): h[:, w + j] = torch.where((u != 0)[:, None], (h[:, w + j].float() + u[:, None] * D).to(h.dtype), h[:, w + j])
        return o
    H = [layers[l].register_forward_hook(see(l)) for l in sorted({gl, rl, layer})] if layer is not None else []; Y = [[] for _ in X]; done = torch.zeros(R, dtype=torch.bool, device=dev); past = None; before = [""] * R; ids = x
    try:
        for t in range(n):
            now.update(step=t, done=done); k = dict(past_key_values=past, use_cache=True) if cache else dict(use_cache=False); pos = (m.cumsum(-1) - 1).clamp(min=0); r = model(ids, attention_mask=m, position_ids=pos[:, -ids.shape[1]:], logits_to_keep=1, **k); past = r.past_key_values if cache else None; z = pick(r.logits[:, -1], U[:, t], temperature); z = torch.where(done, torch.full_like(z, tok.pad_token_id), z); L = z.tolist(); new = []
            for i, (v, d) in enumerate(zip(L, done.tolist())):
                if d: new.append(False); continue
                if v in eos: done[i] = True; new.append(False); continue
                piece = tok.decode([v]); Y[i].append(v); new.append(Resets.starts(before[i], piece)); before[i] = (before[i] + piece)[-40:]
            now["new"] = torch.tensor(new, device=dev)
            if done.all(): break
            m = torch.cat([m, torch.ones(R, 1, dtype=m.dtype, device=dev)], 1); ids = z[:, None] if cache else torch.cat([ids, z[:, None]], 1)
    finally: [h.remove() for h in H]
    if not log: return Y, [dict(tokens=len(y), ended=bool(d)) for y, d in zip(Y, done.tolist())]
    u, y, op = (torch.stack([a[j] for a in log], 1).float().cpu() for j in range(3)); info = []
    for i, t in enumerate(Y):
        k = len(t); a, b, c = u[i, :k], y[i, :k], op[i, :k]; first = torch.nonzero(a); d = dict(tokens=k, ended=bool(done[i]), open=float(c.mean()) if k else 0., opened=bool(c.any()) if k else False, first_push=int(first[0]) + 1 if len(first) else None, spent=float(a.abs().sum()), strength=float(a.mean()) if k else 0., most=float(a.abs().max()) if k else 0., read_end=float(b[-1]) if k and torch.isfinite(b[-1]) else None)
        if trace: d["trace"] = dict(u=[round(v, 2) for v in a.tolist()], y=[round(v, 2) for v in torch.nan_to_num(b, nan=-1).tolist()], open=[int(v) for v in c.tolist()])
        info.append(d)
    return Y, info
