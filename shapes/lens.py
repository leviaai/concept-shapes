"""Directions that the OUTPUT listens to, one per word: rows of W_U J, J = mean over texts and places of d(last layer, now and later) / d(layer l, here).
    J     Gurnee et al. 2026, the Jacobian lens (transformer-circuits.pub/2026/workspace)
    J++   Ayonrinde and Lindsey 2026 (github.com/safety-research/jpp_lens), written anew and SMALLER here:
          - backward pass with their rules: norms are constants, a gated MLP gives each factor half, the activation is a slope
          - places are put into 8 clusters by their state, each with its own mean; the weights of the clusters are learned. They learn them on extraction problems, here: tell the values of the concept apart in the sentences for fitting
          - only rows for the words that are needed, so a text costs one backward pass a word, not one a dimension
Nothing here sees a pair (March -> April)."""
import contextlib
import torch

LEN, SKIP, E = 128, 16, 8


def texts(tok, n=48):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    t = "".join(pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset"))["text"].to_pylist())
    x = tok.encode(t[:LEN * n * 12], add_special_tokens=False); assert len(x) >= LEN * n; return torch.tensor(x[:LEN * n]).reshape(n, LEN)


@contextlib.contextmanager
def relevance(model):
    """their backward rules, for Qwen2: RMSNorm and SwiGLU. The forward pass gives the same numbers"""
    old = []

    def norm(m): return lambda x: m.weight * (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + m.variance_epsilon).detach()).to(x.dtype)

    def mlp(m):
        def f(x):
            g, u = m.gate_proj(x), m.up_proj(x); a = m.act_fn(g).detach(); g = g * (a / torch.where(g.abs() < 1e-6, torch.full_like(g, 1e-6), g)).detach()
            y = .5 * (g * u.detach() + g.detach() * u); return m.down_proj(y + (a * u - y).detach())
        return f
    for m in model.modules():
        n = type(m).__name__
        if n.endswith("RMSNorm") or n.endswith("MLP"): old.append((m, m.__dict__.get("forward"))); m.forward = norm(m) if n.endswith("RMSNorm") else mlp(m)
    try: yield
    finally:
        for m, f in old:
            if f is None: del m.forward
            else: m.forward = f                             # the loader may have put a forward of its own there


def rows(lab, words, rules, layers, batch=8):
    """gradients {layer: [words, places, width]} and states {layer: [places, width]}, for these layers only"""
    m = lab.m; X = texts(lab.tok).to(0); L = lab.L; W = m.lm_head.weight[torch.tensor(words, device=0)].float(); S = None; [p.requires_grad_(False) for p in m.parameters()]; hold = {}; states, grads = [], []
    hooks = [l.register_forward_hook(lambda _, __, o, i=i: hold.__setitem__(i, o[0] if isinstance(o, tuple) else o)) for i, l in enumerate(L)] + [m.model.embed_tokens.register_forward_hook(lambda _, __, o: o.requires_grad_(True))]
    left = (LEN - torch.arange(LEN, device=0)).float()[None, :, None]
    try:
        with (relevance(m.model) if rules else contextlib.nullcontext()), torch.enable_grad():
            for at in range(0, len(X), batch):
                m.model(X[at:at + batch], use_cache=False); H = [hold[i] for i in range(len(L))]; last = H[-1].float()
                g = [torch.stack([(q.float() / left)[:, SKIP:-1].flatten(0, 1).half() for q in torch.autograd.grad((last[:, SKIP:] @ w).sum(), [H[l] for l in layers], retain_graph=j < len(W) - 1)]).cpu() for j, w in enumerate(W)]
                grads.append(torch.stack(g, 1)); states.append(torch.stack([h[:, SKIP:-1].detach().float().flatten(0, 1).cpu() for h in [H[l] for l in layers]])); hold.clear(); del H, last
    finally: [h.remove() for h in hooks]
    g, x = torch.cat(grads, 2), torch.cat(states, 1); return {l: g[i].float() for i, l in enumerate(layers)}, {l: x[i] for i, l in enumerate(layers)}


def clusters(x, k=E, dim=64, rounds=25):
    torch.manual_seed(0); x = x.cuda(); x = x - x.mean(0); x = x / x.norm(dim=1, keepdim=True); p = x @ torch.pca_lowrank(x, dim, center=False)[2]; g = torch.Generator().manual_seed(0); c = p[torch.randperm(len(p), generator=g)[:k].cuda()]
    for _ in range(rounds): a = torch.cdist(p, c).argmin(1); c = torch.stack([p[a == i].mean(0) if (a == i).any() else c[i] for i in range(k)])
    return a


def weigh(C, H, keep=None):
    """C [clusters, words, width], H [sentences, values, width] -> [words, width]. The weights of the clusters come from the values in `keep` only"""
    v = list(range(H.shape[1])) if keep is None else list(keep); h = H[:, v].flatten(0, 1).float().cuda(); h = h - h.mean(0); h = h / h.norm(dim=1).mean(); y = torch.arange(len(v)).repeat(len(H)).cuda(); z = torch.einsum("ewd,nd->enw", C[:, v], h); z = z - z.mean(1, keepdim=True); z = z / z.std()
    w = torch.full((E,), 1 / E, device="cuda", requires_grad=True); s = torch.zeros((), device="cuda", requires_grad=True); opt = torch.optim.Adam([w, s], lr=.05)
    with torch.enable_grad():
        for _ in range(200): opt.zero_grad(); torch.nn.functional.cross_entropy(torch.einsum("e,enw->nw", w, z) * s.exp(), y).backward(); opt.step()
    return torch.einsum("e,ewd->wd", w.detach(), C)


def vectors(lab, words, H, layers, only=("J", "J++"), keep_clusters=False):
    """{"J": {layer: [values, width]}, "J++": ...}. words: a token for every value; H [sentences, values, layers, width]: states of the value in the sentences for fitting (only the weights of J++ use them)"""
    U = lab.m.lm_head.weight[torch.tensor(words, device=0)].float(); out = {"logit": {l: U for l in layers}}      # no Jacobian at all: the control
    for name, rules in (("J", False), ("J++", True)):
        if name not in only: continue
        G, X = rows(lab, words, rules, layers); out[name] = {}
        for l in layers:
            g = G[l].cuda()
            if name == "J": out[name][l] = g.mean(1); continue
            a = clusters(X[l]); C = torch.stack([g[:, a == i].mean(1) if (a == i).any() else torch.zeros_like(g[:, 0]) for i in range(E)]); C = C / C.norm(dim=2, keepdim=True).mean(1, keepdim=True).clamp_min(1e-9)
            if keep_clusters: out[name][l] = C; continue
            out[name][l] = weigh(C, H[:, :, l])
    return out


def swap(V, alpha):
    """their patch: trade the coordinates of two words, leave everything outside their plane alone. to[v]: the value that v becomes"""
    def edit(h, v, to):
        out = h.clone()
        for s in v.unique().tolist():
            B = V[[s, to(s)]].T.double(); B = B / B.norm(dim=0); i = v == s; c = h[i].double() @ torch.linalg.pinv(B).T; out[i] = h[i] + (alpha * (c.flip(1) - c) @ B.T).to(h)
        return out
    return edit
