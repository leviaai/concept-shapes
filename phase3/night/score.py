"""N3: s(y), the gradient of the log-chance of a written text with respect to the memory entries of its prompt (before the rotation by place, all layers, what is read again inside the prompt included), summed over kinds of tokens.
    python -m phase3.night.score MODEL OUT NAME:CONFIG[@ARGUMENT][,NAME:CONFIG] [add | late | late@DIRECTIONS@NAME@STRENGTH: the gradient at the edit that wrote the text, arms NAME|+ and NAME|-]      texts and ratings of these runs -> data/phase3/<model>/night/OUT_scores.pt"""
import json, sys, time
import numpy as np, torch
from torch.utils.checkpoint import checkpoint
from shapes.record import HERE
from phase2.emotion import short
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from .engine import TEMP, Prompts

ROLES = ("head", "stake", "motive", "motive stop", "bridge", "outcome", "outcome stop", "after", "after name", "after stop", "B", "B stop", "task", "end")
SPAN = ("outcome", "outcome stop", "after", "after name", "after stop")


def roles(P, R):
    """[rows, columns]: the kind of every prompt token (-1: padding)"""
    stop = P.has([["."]] * P.n); name = P.has([[" " + r["a"], r["a"]] for r in R]); T = {t: i for i, t in enumerate(ROLES)}; M = torch.full_like(P.x, -1)
    for t in ("head", "stake", "motive", "bridge", "outcome", "after", "B", "task", "end"): M[P.at((t,))] = T[t]
    M[(M == T["motive"]) & stop] = T["motive stop"]; M[(M == T["B"]) & stop] = T["B stop"]; M[(M == T["after"]) & name] = T["after name"]; af = (M == T["after"]) & stop; first = af & (af.int().cumsum(1) == 1); M[af] = T["after stop"]; M[first] = T["outcome stop"]; return M


def likelihood(b, h, Y, ok, temp=TEMP):
    """sum of the log-chances of Y from the states that foretell it, for each row"""
    L = 0
    for j in range(0, Y.shape[1], 16): L = L + checkpoint(lambda h, y, k: ((b.m.lm_head(h).float() / temp).log_softmax(-1).gather(2, y[..., None])[..., 0] * k).sum(1), h[:, j:j + 16], Y[:, j:j + 16], ok[:, j:j + 16], use_reentrant=False)
    return L


def through(b, P, Y, prep, G, mode="late", C=None):
    """states that foretell Y when the entries get prep x G: differentiable in G. G: [parts][rows or 1, kinds, width]. late: C = the clean memory (fill), filled in here if missing"""
    n, w = P.n, P.w; v = lambda g, W: torch.einsum("ncr,nrd->ncd", W, g.expand(n, -1, -1))
    if mode == "late":
        C = C or P.fill(None); D = DynamicCache(); W = prep[:, :-1]; cs = tuple(t.clone() for t in b.m.model.rotary_emb(P.x[:, :1].float(), P.pos[:, :-1])); H = C.layers[0].keys.shape[1]; split = lambda x: x.view(n, w - 1, H, -1).transpose(1, 2)
        for l, L in enumerate(C.layers): k, u = split(v(G[2 * l], W)), split(v(G[2 * l + 1], W)); D.update(L.keys.clone() + apply_rotary_pos_emb(k, k, *cs)[0].to(L.keys.dtype), L.values.clone() + u.to(L.values.dtype), l)
        m = torch.cat([P.mask, torch.ones_like(Y[:, 1:])], 1); pos = P.len[:, None] - 1 + torch.arange(Y.shape[1], device=0)[None]; return b.m.model(torch.cat([P.x[:, -1:], Y[:, :-1]], 1), attention_mask=m, position_ids=pos, past_key_values=D, use_cache=True).last_hidden_state
    H = [b.module(p).register_forward_hook(lambda _, __, o, g=g: o + torch.nn.functional.pad(v(g, prep), (0, 0, 0, o.shape[1] - w)).to(o.dtype)) for p, g in zip(b.parts, G)]
    try: x = torch.cat([P.x, Y[:, :-1]], 1); m = torch.cat([P.mask, torch.ones_like(Y[:, :-1])], 1); return b.m.model(x, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), use_cache=False).last_hidden_state[:, w - 1:]
    finally: [q.remove() for q in H]


def grads(b, P, Y, prep, mode="add", base=None):
    """d log P(Y) / d entries, for each row by itself. prep: [rows, columns, kinds]; -> [rows, kinds, parts, width], log-chance. Hidden checkpoints need the hooks again in the backward pass, so "add" keeps them until the gradient is there. base (late only): [parts][rows, kinds, width], an edit that is already there"""
    G = [torch.zeros(P.n, prep.shape[-1], b.d, device=0, requires_grad=True) for _ in b.parts]; ok = P.alive(Y)
    if mode == "late": L = likelihood(b, through(b, P, Y, prep, G if base is None else [g + v for g, v in zip(G, base)]), Y, ok); return torch.stack(torch.autograd.grad(L.sum(), G), 2), L.detach()
    w = P.w; H = [b.module(p).register_forward_hook(lambda _, __, o, g=g: o + torch.nn.functional.pad(torch.einsum("ncr,nrd->ncd", prep, g), (0, 0, 0, o.shape[1] - w)).to(o.dtype)) for p, g in zip(b.parts, G)]
    try: x = torch.cat([P.x, Y[:, :-1]], 1); m = torch.cat([P.mask, torch.ones_like(Y[:, :-1])], 1); L = likelihood(b, b.m.model(x, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), use_cache=False).last_hidden_state[:, w - 1:], Y, ok); g = torch.autograd.grad(L.sum(), G)
    finally: [q.remove() for q in H]
    return torch.stack(g, 2), L.detach()


def tokens(b, T, n=80):
    X = [b.E(t)[:n] for t in T]; X = [x + [b.eos] if len(x) < n - 1 else x for x in X]; w = max(map(len, X)); return torch.tensor([x + [b.eos] * (w - len(x)) for x in X], device=0)


def main(model, out, src, mode="add", size=16):
    from . import configs
    from .engine import Model
    t0 = time.time(); b = Model(model); mode == "add" and (b.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)), b.m.train()); J = []; rows = None; at0 = None; ro = [ROLES.index(r) for r in (SPAN if b.d > 1024 else ROLES)]          # wide entries (OLMo): only the kinds that are edited
    if "@" in mode: mode, dirs, nm, x = mode.split("@"); at0 = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{dirs}_directions.pt")[nm]["D"].float().cuda() * float(x); sp = [ro.index(ROLES.index(r)) for r in SPAN]; full = torch.zeros(len(b.parts), len(ro), b.d, device=0); full[:, sp] = at0
    for s in src.split(","):
        name, c = s.split(":"); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); G = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_read.npz"); R = getattr(configs, c.split("@")[0])(b, *c.split("@")[1:])["rows"]; R = [R[q["i"]] for q in F["rows"]]; rows = rows or R; assert [(r["a"], r["k"], r["after"]) for r in R] == [(r["a"], r["k"], r["after"]) for r in F["rows"]]
        J += [dict(i=i, arm=a, t=t, f=G[a][i, j].tolist()) for a, v in F["texts"].items() for i, x in enumerate(v) for j, t in enumerate(x)]
    order = sorted(range(len(J)), key=lambda j: (len(b.E("".join(s for _, s in rows[J[j]["i"]]["pieces"]["none"]))) // 12, J[j]["i"])); S = torch.zeros(len(J), len(ro), len(b.parts), b.d, dtype=torch.float16); L = torch.zeros(len(J)); N = torch.zeros(len(rows), len(ro)); print("texts", len(J), "ready", round(time.time() - t0), "s", flush=True)
    for at in range(0, len(order), size):
        ix = order[at:at + size]; r = [rows[J[j]["i"]] for j in ix]; P = Prompts(b, [q["pieces"]["none"] for q in r]); M = roles(P, r); W = torch.stack([M == k for k in ro], -1).float(); g, l = grads(b, P, tokens(b, [J[j]["t"] or "-" for j in ix]), W, mode, None if at0 is None else [full[q][None] * torch.tensor([{"+": 1., "-": -1.}.get(J[j]["arm"][-1], 0.) for j in ix], device=0)[:, None, None] for q in range(len(b.parts))]); S[ix] = g.half().cpu(); L[ix] = l.float().cpu(); N[[J[j]["i"] for j in ix]] = W.sum(1).cpu()
        if at // size in (0, 5, 50) or at // size % 100 == 0: print(at + len(ix), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB; log-chance", round(float(l.mean()), 1), "| largest", round(float(g.abs().max()), 3), "finite", bool(torch.isfinite(g).all()), flush=True)
    torch.save(dict(S=S, L=L, count=N, jobs=[{k: v for k, v in j.items() if k != "t"} for j in J], rows=[{k: v for k, v in r.items() if k != "pieces"} for r in rows], roles=[ROLES[k] for k in ro], parts=b.parts), f"{HERE}/data/phase3/{short(model)}/night/{out}_scores.pt"); print("saved", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
