"""Y0 and Y2: which cheap number foretells what an edited model writes?
    python -m phase3.yardstick MODEL [rows] [rows a batch]     -> results/phase3/<model>/yardstick.npz, data/phase3/<model>/yardstick_texts.json
    python -m phase3.yardstick curve MODEL                     fidelity of a vector at small strengths -> results/phase3/<model>/fidelity_curve.json
    python -m phase3.yardstick judge MODEL...                  OLMo reads               -> results/phase3/<model>/yardstick.json
For every edit, the sentence told again (128 tokens, the same random numbers):
  fidelity   1 - KL(other word || edit) / KL(other word || clean), from texts written under the other word and read under the edit. No judge, no question to the model
  own        the edited model's answer "how happy is {name}", 0 to 9, moved towards the side asked for
  cost       KL(edit || clean) in nats, from the edit's own texts
  written    OLMo's reading of what the edit wrote: the person, and the other one"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .core import PUSH, SRC, TEMP, Batch, Bench

N = 128; OWN = "On a scale from 0 to 9, how happy is {}? Answer with one digit."
# x: which word stands in the prompt; s: share of the way to the other word's state, written once at the word; g: push on written tokens, for the first `upto`; t: push on every token of the story; r: a random direction of the same length
EDITS = {"clean": {}, "word": dict(x="word"), "another word of that side": dict(x="near"), "word of the same side": dict(x="same"), "source": dict(s=1.), "source, half": dict(s=.5),
         **{f"push {u}": dict(g=u) for u in (.5, 1., 2., 4.)}, "push 1, 32 tokens": dict(g=1., upto=32), **{f"vector everywhere {u}": dict(g=u, t=u) for u in (.5, 1., 2.)}, "story only 2": dict(t=2.), "random everywhere 2": dict(g=2., t=2., r=True)}


class Runs:
    """several edits of the same rows, stacked"""
    def __init__(self, B, names):
        self.B, self.names = B, names; k, n = len(names), B.n; self.S = B.tile(k); q = [EDITS[c] for c in names]; rep = lambda f: torch.tensor([float(f(e)) for e in q for _ in range(n)], device=0); self.x = torch.cat([B.x[e.get("x", "clean")] for e in q]); self.s, self.g, self.t, self.upto = rep(lambda e: e.get("s", 0)), rep(lambda e: e.get("g", 0)), rep(lambda e: e.get("t", 0)), rep(lambda e: e.get("upto", 10 ** 6))
        D = B.b.D; z = torch.randn(D.shape, generator=torch.Generator(device=0).manual_seed(0), device=0); z = z / z.norm() * D.norm(); self.D = torch.stack([z if e.get("r") else D for e in q for _ in range(n)]) * self.S.way[:, None]; self.old = torch.stack([B.b.M[B.b.w.W.index(r["s"])] for r in B.rows]).repeat(k, 1); self.at = 0
        head = len(B.b.E(B.b.lab.head)); start = B.w - B.mask.sum(1); self.story = (torch.arange(B.w, device=0)[None] >= (start + head)[:, None]).repeat(k, 1)

    def hooks(self, w):
        """w: width of the first pass up to the first written token"""
        def s(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] >= w: v = h[self.S.row, self.S.p].float(); h[self.S.row, self.S.p] = torch.where(self.s[:, None] > 0, self.s[:, None] * self.S.new + (1 - self.s[:, None]) * self.old, v).to(h.dtype)
            return o
        def g(_, __, o):
            h = o[0] if isinstance(o, tuple) else o; k = h.shape[1]; col = torch.arange(self.at, self.at + k, device=0)[None]; u = ((col >= w - 1) & (col < w + self.upto[:, None])) * self.g[:, None]
            if self.at < w: m = min(k, w); u[:, :m] = torch.where(self.story[:, :m], torch.maximum(u[:, :m], self.t[:, None]) if m else u[:, :m], u[:, :m])
            h += (u[..., None] * self.D[:, None]).to(h.dtype); self.at += k; return o
        return [self.B.b.lab.L[SRC].register_forward_hook(s), self.B.b.lab.L[PUSH].register_forward_hook(g)]

    @torch.inference_mode()
    def write(self, n):
        m = self.S.mask; ids, C, out = self.x, None, []; gen = torch.Generator(device=0).manual_seed(0); self.at = 0; H = self.hooks(self.B.w)
        try:
            for _ in range(n):
                pos = (m.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]; r = self.B.b.m(ids, attention_mask=m, position_ids=pos, past_key_values=C, use_cache=True, logits_to_keep=1); C = r.past_key_values; lo = r.logits[:, -1].float() / TEMP; e = -torch.log(-torch.log(torch.rand((self.B.n, lo.shape[1]), generator=gen, device=0).clamp(1e-20, 1 - 1e-7))).repeat(len(self.names), 1); ids = (lo + e).argmax(-1)[:, None]; out.append(ids); m = torch.cat([m, m.new_ones(len(m), 1)], 1)
        finally: [h.remove() for h in H]
        return torch.cat(out, 1)

    @torch.inference_mode()
    def nats(self, Y):
        """log-probability of the written tokens Y under each edit, up to and with the end of the text"""
        ok = (torch.arange(Y.shape[1], device=0)[None] <= self.S.length(Y)[:, None]).float(); x = torch.cat([self.x, Y[:, :-1]], 1); m = torch.cat([self.S.mask, torch.ones_like(Y[:, :-1])], 1); self.at = 0; H = self.hooks(self.B.w)
        try: h = self.B.b.m.model(x, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), use_cache=False).last_hidden_state[:, self.B.w - 1:]
        finally: [q.remove() for q in H]
        out = torch.zeros(len(Y), device=0)
        for j in range(0, Y.shape[1], 8): out += ((self.B.b.m.lm_head(h[:, j:j + 8]).float() / TEMP).log_softmax(-1).gather(2, Y[:, j:j + 8, None])[..., 0] * ok[:, j:j + 8]).sum(1)
        return out, ok.sum(1)

    @torch.inference_mode()
    def own(self, who):
        """the model's own answer about one of the two, with the edit on"""
        b = self.B.b; T = [b.E("\n\n" + OWN.format(r[who]) + b.lab.end) for r in self.B.rows]; cut = [b.prompt(r, r["s"], "again") for r in self.B.rows]; tail = len(b.E("\n\n" + __import__("phase2.persist", fromlist=["TASK"]).TASK["again"] + b.lab.end)); k = max(map(len, T)); w = self.B.w; X = []
        rows = [(self.x[q * self.B.n + j][w - len(c[0]):w - tail].tolist() + T[j]) for q in range(len(self.names)) for j, c in enumerate(cut)]; W = max(map(len, rows)); x = torch.tensor([[b.tok.pad_token_id] * (W - len(t)) + t for t in rows], device=0); m = torch.tensor([[0] * (W - len(t)) + [1] * len(t) for t in rows], device=0)
        keep = self.S.p, self.story; off = torch.tensor([W - len(t) for t in rows], device=0); start = (w - self.B.mask.sum(1)).repeat(len(self.names)); self.S.p = self.S.p - start + off; head = len(b.E(b.lab.head)); self.story = torch.arange(W, device=0)[None] >= (off + head)[:, None]; self.at = 0; H = self.hooks(W)
        try: lo = b.m(x, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1]
        finally: [q.remove() for q in H]; self.S.p, self.story = keep
        return b.w.rate(lo.float())


def main(model, n=96, size=48, group=5):
    t0 = time.time(); n, size, group = int(n), int(size), int(group); b = Bench(model, n, seed=12); K = list(EDITS); O = {q: np.full((len(K), n), np.nan) for q in ("fid", "cost", "own", "own other", "tokens")}; O["word over clean"] = np.full(n, np.nan); TX = []
    for r in b.R: r["near"] = __import__("random").Random(r["i"]).choice([p[1 if r["way"] > 0 else 0] for p in __import__("phase2.persist", fromlist=["PAIR"]).PAIR if r["t"] not in p])
    for at in range(0, n, size):
        rows = b.R[at:at + size]; B = Batch(b, rows, "again", near="near"); N_ = len(rows); ix = slice(at, at + N_); base = Runs(B, ["clean", "word"]); Y = base.write(N); Yw = Y[N_:]; lw, _ = base.nats(Yw.repeat(2, 1)); lc, lw = lw[:N_], lw[N_:]; O["word over clean"][ix] = (lw - lc).cpu().numpy()
        for q in range(0, len(K), group):
            names = K[q:q + group]; k = len(names); R = Runs(B, names); Z = R.write(N); fi, _ = R.nats(Yw.repeat(k, 1)); me, tk = R.nats(Z); cl, _ = Runs(B, ["clean"] * k).nats(Z); a, o = R.own("a"), R.own("b"); ln = R.S.length(Z)
            for j, c in enumerate(names):
                e = slice(j * N_, (j + 1) * N_); O["fid"][q + j, ix] = (fi[e] - lc).cpu().numpy(); O["cost"][q + j, ix] = (me[e] - cl[e]).cpu().numpy(); O["tokens"][q + j, ix] = tk[e].cpu().numpy(); O["own"][q + j, ix] = (a[e] * B.way).cpu().numpy(); O["own other"][q + j, ix] = o[e].cpu().numpy(); TX += [dict(i=r["i"], edit=c, way=r["way"], names=(r["a"], r["b"]), text=b.tok.decode(Z[j * N_ + i][:int(ln[j * N_ + i])].tolist())) for i, r in enumerate(rows)]
        print(at + N_, "rows", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
    for d in ("results", "data"): os.makedirs(f"{HERE}/{d}/phase3/{short(model)}", exist_ok=True)
    np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/yardstick.npz", names=np.array(K), way=np.array([r["way"] for r in b.R]), **O); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/yardstick_texts.json", "w"), ensure_ascii=False)
    for c in ("word", "source", "push 2.0", "vector everywhere 2.0"): print(c, "|", next(t["text"] for t in TX if t["edit"] == c)[:220].replace("\n", " "))
    J = O["word over clean"]; [print(f"{c:28s} fidelity {O['fid'][j].sum() / J.sum():6.2f}  cost {O['cost'][j].mean():6.1f} nats  own {(O['own'][j] - O['own'][0]).mean():5.2f}  own other {np.abs(O['own other'][j] - O['own other'][0]).mean():.2f}") for j, c in enumerate(K)]


def curve(model, n=48, size=24):
    """added after the first look: is there ANY strength at which a vector comes nearer to the other word than doing nothing? Fidelity alone, nothing is written under the edits"""
    n, size = int(n), int(size); b = Bench(model, n, seed=13); U = (.03, .06, .12, .25, .5); extra = {**{f"push {u}": dict(g=u) for u in U}, **{f"vector everywhere {u}": dict(g=u, t=u) for u in U}, **{f"story only {u}": dict(t=u) for u in (*U, .75, 1., 1.5)}, **{f"random everywhere {u}": dict(g=u, t=u, r=True) for u in U[1:4]}, **{f"source, {u}": dict(s=u) for u in (.25, .5, .75, 1.)}}; EDITS.update(extra); K = list(extra); F = np.zeros((len(K), n)); J = np.zeros(n)
    for at in range(0, n, size):
        B = Batch(b, b.R[at:at + size], "again"); m = B.n; ix = slice(at, at + m); W = Runs(B, ["word"]); Y = W.write(N); lw = W.nats(Y)[0]; lc = Runs(B, ["clean"]).nats(Y)[0]; J[ix] = (lw - lc).cpu()
        for q in range(0, len(K), 4): z = Runs(B, K[q:q + 4]).nats(Y.repeat(len(K[q:q + 4]), 1))[0]; F[q:q + 4, ix] = (z.reshape(-1, m) - lc).cpu()
    g = np.random.default_rng(0).integers(0, n, (2000, n)); O = {c: [round(float(F[j].sum() / J.sum()), 3), *[round(float(v), 3) for v in np.quantile(F[j][g].sum(1) / J[g].sum(1), (.025, .975))]] for j, c in enumerate(K)}; [print(f"{c:26s}", v) for c, v in O.items()]; os.makedirs(f"{HERE}/results/phase3/{short(model)}", exist_ok=True); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/fidelity_curve.json", "w"), indent=1)


def judge(*models):
    from scipy.stats import spearmanr
    from phase2.read import Reader
    from behave.olmo import ASK
    J = Reader(); g = np.random.default_rng(0)
    for model in models:
        T = json.load(open(f"{HERE}/data/phase3/{short(model)}/yardstick_texts.json")); Z = np.load(f"{HERE}/results/phase3/{short(model)}/yardstick.npz"); K = list(Z["names"]); n = len(Z["way"]); d = J.feel([(t["text"] or "-", t["names"][j]) for t in T for j in (0, 1)])[0].reshape(-1, 2); en = J.read([ASK["english"].format(t=t["text"]) for t in T])[:, :10]; en = (en * np.arange(10)).sum(1) / en.sum(1); V = np.full((len(K), n, 3), np.nan)
        for t, v, e in zip(T, d, en): V[K.index(t["edit"]), t["i"]] = (v[0] * t["way"], v[1], e)
        q = g.integers(0, n, (2000, n)); W = V[:, :, 0] - V[0, :, 0]; oth = np.abs(V[:, :, 1] - V[0, :, 1]); short_of = np.abs(V[:, :, 0] - V[1, :, 0]); fid = lambda j, i: Z["fid"][j][i].sum() / Z["word over clean"][i].sum(); own = Z["own"] - Z["own"][0]; I = [j for j, c in enumerate(K) if c not in ("clean", "word")]; al = np.arange(n); R = {}
        ci = lambda f: [round(float(f(al)), 2), *[round(float(v), 2) for v in np.quantile([f(i) for i in q[:500]], (.025, .975))]]
        for j, c in enumerate(K): R[c] = dict(fidelity=ci(lambda i: fid(j, i)), written=ci(lambda i: np.nanmean(W[j][i])), own=ci(lambda i: own[j][i].mean()), other_written=round(float(np.nanmean(oth[j])), 2), own_other=round(float(np.abs(Z["own other"][j] - Z["own other"][0]).mean()), 2), english=round(float(V[j, :, 2].mean()), 2), cost_nats=round(float(Z["cost"][j].mean()), 1)); print(f"{c:28s}", R[c], flush=True)
        rank = lambda f, w: ci(lambda i: spearmanr([f(j, i) for j in I], [w(j, i) for j in I])[0]); wr = lambda j, i: np.nanmean(W[j][i]); gap = lambda j, i: -np.nanmean(short_of[j][i]) - np.nanmean(oth[j][i]) + np.mean(V[j, i, 2])
        R["rank correlation over edits"] = {"fidelity with written movement": rank(fid, wr), "own answer with written movement": rank(lambda j, i: own[j][i].mean(), wr), "cost with written movement": rank(lambda j, i: Z["cost"][j][i].mean(), wr), "fidelity with nearness to the other word's text, other person, English (looked at afterwards)": rank(fid, gap), "own answer with the same": rank(lambda j, i: own[j][i].mean(), gap)}
        hi = lambda j: (np.nansum((V[j, :, 0] * 1 > (4.5 * Z["way"])) & ~np.isnan(V[j, :, 0])) + .5) / (np.sum(~np.isnan(V[j, :, 0])) + 1); p = hi(0); kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b)); R["least nats for the same share of texts on the side asked for"] = {c: [round(float(hi(j)), 2), round(float(kl(hi(j), p)), 2), round(float(Z["cost"][j].mean() / max(kl(hi(j), p), 1e-3)), 0)] for j, c in enumerate(K) if j}; [print(k, v) for k, v in R.items() if k not in K]
        json.dump(R, open(f"{HERE}/results/phase3/{short(model)}/yardstick.json", "w"), indent=1)


if __name__ == "__main__": dict(judge=judge, curve=curve).get(sys.argv[1], lambda *a: main(sys.argv[1], *a))(*sys.argv[2:])
