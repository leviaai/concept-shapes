"""The gate without an oracle: the edited copy of an entry gets the key k + g. Attention is exp(q.k), so the copy is read exp(q.g) times as much as the original: a fixed vector g that the model's own queries meet only when a feeling is about to be written hides the edit while the event is told.
One write to the memory; the originals (keys and values) stay as they are. g lives in the dimensions of a head that turn slowly with the place, so that it means the same at every distance.
    python -m phase4.keygate fit MODEL      queries of the unedited model on its own bank texts (run n3p) -> g for every head of the channel and of the recipe, families left out for the test
"""
import json, re, sys, time
import numpy as np, torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.engine import Prompts
from .gate import FEELING

CHANNEL = ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3))


def slow(b, reach=250, turn=.6):
    """dimensions of a head that turn by less than `turn` over `reach` tokens [width of a head]"""
    f = b.m.model.rotary_emb.inv_freq; s = (f * reach < turn).float(); return torch.cat([s, s]).cuda()


def labels(b, T, A, B):
    """for every token of a text: is a feeling about to be written, and is the person named last A? [texts][tokens + 1]"""
    O = []
    for t, a, z in zip(T, A, B):
        ids = b.E(t)[:79]; v = []
        for j in range(len(ids) + 1): s = b.tok.decode(ids[:j]); v.append((bool(FEELING.search(s)), s.rfind(a) >= s.rfind(z)))
        O.append(v)
    return O


def logistic(X, y, lam, steps=60, weight=None):
    """no constant: what shifts the gate has to come from the queries themselves. Both classes weigh the same"""
    w = torch.zeros(X.shape[1], device=X.device, dtype=X.dtype); v = torch.ones_like(w[:1]).expand(len(y)) if weight is None else weight.to(X.dtype); c = torch.where(y > 0, .5 * v / v[y > 0].sum(), .5 * v / v[y <= 0].sum()); s = torch.where(y > 0, 1., -1.).to(X.dtype)
    for _ in range(steps):
        p = torch.sigmoid(-s * (X @ w)); g = -(X.T @ (c * s * p)) + lam * w; H = (X.T * (c * p * (1 - p))) @ X + lam * torch.eye(len(w), device=X.device, dtype=X.dtype); d = torch.linalg.solve(H, g); w = w - d
        if float(d.norm()) < 1e-6 * (1 + float(w.norm())): break
    return w


def auc(s, y): o = np.argsort(np.argsort(s)); p = y > 0; return float((o[p].mean() - (p.sum() - 1) / 2) / (~p).sum())


def fit(model, texts="4", lam="1e-4"):
    """several query heads (7 in Qwen 7B) read one key/value head: g has to hold for all of them. Every query counts by the attention it pays to the stretch (among the prompt's entries)"""
    from phase3.night import configs
    from phase3.night.directions import stretch
    from phase3.night.engine import Model
    from phase3.night.score import tokens
    t0 = time.time(); b = Model(model); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/n3p.json")); R = configs.n3p(b)["rows"]; n = int(texts); J = json.load(open(f"{HERE}/results/phase3/{short(model)}/night/n3_recipe.json")); heads = sorted({*CHANNEL, *(tuple(map(int, h[1:].split("."))) for h in J["16"])}); per = b.m.config.num_attention_heads // b.m.config.num_key_value_heads; Q, A = ({h: [] for h in heads} for _ in range(2)); Y, K, who = [], [], []
    for at in range(0, len(R), 24):
        r = R[at:at + 24]; T = [F["texts"]["none|"][at + i][j] for i in range(len(r)) for j in range(n)]; P = Prompts(b, [x["pieces"]["none"] for x in r]); y = tokens(b, T); got = {}; C = P.fill(None); on = (stretch(P, r).sum(-1) > 0)[:, :-1]; H = [b.L[l].self_attn.q_proj.register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, o.float())) for l in {h[0] for h in heads}]
        try: P.states(None, y)
        finally: [h.remove() for h in H]
        L = labels(b, T, [x["a"] for x in r for _ in range(n)], [x["b"] for x in r for _ in range(n)]); ix = [(i, j) for i, v in enumerate(L) for j in range(min(len(v), y.shape[1]))]; i, j = (torch.tensor(v, device=0) for v in zip(*ix)); pos = P.len.repeat_interleave(n)[:, None] - 1 + torch.arange(y.shape[1], device=0)[None]; cs = b.m.model.rotary_emb(y[:, :1].float(), pos)
        for l, h in heads:
            q = got[l].view(len(T), y.shape[1], -1, 128)[:, :, h * per:(h + 1) * per]; u = q.transpose(1, 2); u = apply_rotary_pos_emb(u, u, *cs)[0]; lo = torch.einsum("nhtd,ncd->nhtc", u, C.layers[l].keys[:, h].float().repeat_interleave(n, 0)) / 128 ** .5; lo = lo.masked_fill(P.mask[:, None, None, :-1].repeat_interleave(n, 0) == 0, -1e9).softmax(-1); a = (lo * on.repeat_interleave(n, 0)[:, None, None]).sum(-1).transpose(1, 2); Q[(l, h)].append(q[i, j].half().cpu()); A[(l, h)].append(a[i, j].cpu())
        Y += [L[a][c][0] for a, c in ix]; who += [L[a][c][1] for a, c in ix]; K += [r[a // n]["k"] for a, _ in ix]
    y = torch.tensor(Y, device=0).float(); k = np.array(K); print("tokens", len(Y), "feeling", round(float(y.mean()), 3), "about A", round(float(np.mean(who)), 3), round(time.time() - t0), "s", flush=True); S = slow(b).cuda(); G, O = {}, {}; fam = np.unique(k); te = torch.tensor(np.isin(k, fam[::4]), device=0); ab = torch.tensor(who, device=0)
    for h in heads:
        X = torch.cat(Q[h]).cuda().double() / 128 ** .5; c = torch.cat(A[h]).cuda().double(); f, t = y > 0, y <= 0; read = dict(at_feeling_about_A=round(float(c[f & ab].sum(1).mean()), 3), telling_about_A=round(float(c[t & ab].sum(1).mean()), 3), about_B=round(float(c[~ab].sum(1).mean()), 3)); yy = y[:, None].expand(-1, per); o = {}
        for name, mask in (("slow", S.double()), ("all", torch.ones(128, device=0, dtype=torch.double))):
            fl = lambda m: ((X * mask)[m].reshape(-1, 128), yy[m].reshape(-1), c[m].reshape(-1)); x, l, v = fl(~te); w = logistic(x, l, float(lam), weight=v); x, l, v = fl(te); s = x @ w; shift = lambda m: round(float((v[m] * s[m].clamp(max=20).exp()).sum() / v[m].sum()), 3); o[name] = dict(read_open=shift(l > 0), read_shut=shift(l <= 0), open=wq(s[l > 0], v[l > 0]), shut=wq(s[l <= 0], v[l <= 0]), length=round(float(w.norm()), 1))
            if name == "slow": x, l, v = fl(torch.ones_like(te)); G[h] = logistic(x, l, float(lam), weight=v).float().cpu()
        O[f"{h[0]}.{h[1]}"] = dict(attention=read, **o); print(h, O[f"{h[0]}.{h[1]}"], flush=True)
    torch.save(dict(G=G, slow=S.cpu()), f"{HERE}/data/phase4/{short(model)}/gate.pt"); json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/gate.json", "w"), indent=1); print("done", round(time.time() - t0), "s")


def wq(s, v, p=(.1, .5, .9)): o = s.argsort(); c = v[o].cumsum(0) / v.sum(); return [round(float(s[o[int((c < q).sum().clamp(max=len(s) - 1))]]), 2) for q in p]


class Keyed(Prompts):
    """e["copy"] = {(layer, key/value head): g}: the edit goes into copies of the entries of the stretch, in these heads only, with keys k + g and values v + edit; the originals stay as they are.
    The copies are longer memory of THESE heads: to every other head they do not exist (a mask; empty entries would take attention away)"""
    @torch.inference_mode()
    def fill(self, e=None, clean=None, fresh=False):
        if not (e and "copy" in e): return super().fill(e, clean, fresh)
        b = self.b; on = (e["W"].abs().sum(-1) > 0)[:, :-1]; c = torch.nonzero(on.any(0))[:, 0]; lo, hi = int(c[0]), int(c[-1]) + 1; C = super().fill(None); E = super().fill({k: v for k, v in e.items() if k in ("D", "W", "mode")}); cs = tuple(x[:, lo:hi] for x in b.m.model.rotary_emb(self.x[:, :1].float(), self.pos[:, :-1])); N = DynamicCache()
        for l, (A, Z) in enumerate(zip(C.layers, E.layers)):
            k, v = torch.zeros_like(A.keys[:, :, lo:hi]), torch.zeros_like(A.values[:, :, lo:hi])
            for (m, h), g in e["copy"].items():
                if m == l: u = g.to(k.device).float()[None, None, None].expand(self.n, 1, hi - lo, -1); k[:, h] = A.keys[:, h, lo:hi] + apply_rotary_pos_emb(u, u, *cs)[0][:, 0].to(k.dtype); v[:, h] = Z.values[:, h, lo:hi]
            N.update(torch.cat([A.keys, k], 2), torch.cat([A.values, v], 2), l)
        self.wide = on[:, lo:hi].to(self.mask.dtype); return N

    def inside(self, e, f):
        """runs f with the longer memory in place"""
        C = self.fill(e); keep, a = self.mask, self.w - 1; z = a + self.wide.shape[1]; cf = self.b.m.config; per = cf.num_attention_heads // cf.num_key_value_heads; H = []
        def pre(l):
            heads = [h for m, h in e["copy"] if m == l]; own = torch.zeros(cf.num_attention_heads, dtype=torch.bool, device=0)
            for h in heads: own[h * per:(h + 1) * per] = True
            def g(_, args, kw):
                M = kw["attention_mask"]; M = (M.expand(-1, len(own), -1, -1) if heads else M).clone(); M[:, ~own if heads else slice(None), :, a:z] = False if M.dtype == torch.bool else torch.finfo(M.dtype).min; kw["attention_mask"] = M; return args, kw
            return g
        try: H = [L.self_attn.register_forward_pre_hook(pre(l), with_kwargs=True) for l, L in enumerate(self.b.L)]; self.mask = torch.cat([keep[:, :-1], self.wide, keep[:, -1:]], 1); self.fill = lambda *_, **__: C; return f()
        finally: self.mask = keep; self.__dict__.pop("fill", None); [h.remove() for h in H]

    def write(self, e=None, k=8, n=80, seed=0, **more):
        f = lambda: super(Keyed, self).write(e, k, n, seed, **more); return self.inside(e, f) if e and "copy" in e else f()

    def states(self, e, Y, **more):
        f = lambda: super(Keyed, self).states(e, Y, **more); return self.inside(e, f) if e and "copy" in e else f()


if __name__ == "__main__": fit(*sys.argv[2:])
