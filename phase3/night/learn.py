"""N4b: the same edit, fitted by gradient descent. Target: the model's own texts, reweighted by their rating,  Q*(y|c) ~ P(y|c) exp( +-lam f(y) ).  Q* keeps P(y | f, c): it changes how often a rating comes up and nothing else, which is what "lossless" can mean for a target that other things depend on.
One D for both signs: +D has to make the better texts likely, -D the worse ones.
    python -m phase3.night.learn MODEL OUT NAME SRC[,SRC] [steps] [lam] [init] [rows a step] [rate]     -> adds NAME to data/.../OUT_directions.pt (D at strength 1)
SRC: NAME:CONFIG of a run that has been judged; only arm "none|" (texts of the unedited model) unless SRC ends in "+" (then all arms of a story, weighted back by their chance under the unedited model is NOT done: a distillation)"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .engine import Prompts
from .score import SPAN, likelihood, through, tokens


def main(model, out, name, src, steps=400, lam=1.5, init="", size=24, rate=.03, hold=6, q=0):
    from . import configs
    from .directions import natural, stretch
    from .engine import Model
    t0 = time.time(); steps, lam, size, rate, q = int(steps), float(lam), int(size), float(rate), int(q); b = Model(model); F0 = f"{HERE}/data/phase3/{short(model)}/night/"; _, _, sc = natural(model, out); sc = sc.cuda(); E = torch.load(F0 + f"{out}_directions.pt"); th = (torch.zeros(len(b.parts), len(SPAN), b.d, device=0) if not init else E[init.split("@")[0]]["D"].cuda().float() * float(init.split("@")[1]) / sc).requires_grad_(True); ST = []
    for s in src.split(","):
        n, c = s.rstrip("+").split(":"); F = json.load(open(F0 + n + ".json")); G = np.load(f"{HERE}/results/phase3/{short(model)}/night/{n}_read.npz"); R = getattr(configs, c.split("@")[0])(b, *c.split("@")[1:])["rows"]; R = [R[r["i"]] for r in F["rows"]]
        for i, r in enumerate(R):
            T = [(t, float(G[a][i, j, q])) for a in F["texts"] if s.endswith("+") or a == "none|" for j, t in enumerate(F["texts"][a][i]) if np.isfinite(G[a][i, j, q])]; f = np.array([v for _, v in T])
            if len(T) > (1 if os.environ.get("SMALL") else 3) and f.std() > .15: ST.append((r, [t for t, _ in T], [np.exp(w * lam * (f - f.mean())) / np.exp(w * lam * (f - f.mean())).sum() for w in (1, -1)], f))
    val = [s for s in ST if s[0]["k"] % hold == 0]; tr = [s for s in ST if s[0]["k"] % hold]; g = np.random.default_rng(0); opt = torch.optim.Adam([th], lr=rate, betas=(.9, .99)); print("stories", len(tr), "+", len(val), "held out; the tilt moves f by", round(float(np.mean([(w[0] - w[1]) @ f for _, _, w, f in ST])), 2), "nats", round(float(np.mean([(v * np.log(v * len(v) + 1e-12)).sum() for _, _, w, _ in ST for v in w])), 2), flush=True)
    def batch(S, pick):
        """-> mean over rows of log P_sD(y) for the drawn texts"""
        r = [s[0] for s in S for _ in (0, 1)]; P = Prompts(b, [x["pieces"]["none"] for x in r]); Y = tokens(b, [s[1][pick(s, j)] or "-" for s in S for j in (0, 1)]); W = stretch(P, r) * torch.tensor([1., -1.] * len(S), device=0)[:, None, None]; D = th * sc; return likelihood(b, through(b, P, Y, W, [d[None] for d in D]), Y, P.alive(Y)), P, Y
    gv = np.random.default_rng(1); fixed = [(s, [int(gv.choice(len(s[1]), p=w)) for w in s[2]]) for s in val for _ in range(3)][:96]
    def check():
        with torch.no_grad():
            L = 0; keep = th.data.clone()
            for z in (1., 0.):
                th.data = keep * z; L = L + (1 if z else -1) * sum(batch([s for s, _ in fixed[a:a + 12]], lambda s, j, it=iter([p[j] for _, p in fixed[a:a + 12] for j in (0, 1)]): next(it))[0].sum().item() for a in range(0, len(fixed), 12)) / (2 * len(fixed))
            th.data = keep; return L
    best = (-1e9, None, 0); seen = []
    for t in range(steps + 1):
        if t % 50 == 0:
            v = check(); print(f"step {t:4d} gain on held-out families {v:+.3f} nats a text | size {float(th.detach().norm()):.1f} | training {np.mean(seen[-50:]) if seen else 0:+.2f} | {time.time() - t0:.0f} s", flush=True)
            if v > best[0]: best = (v, th.detach().clone(), t)
        ix = g.choice(len(tr), size // 2, replace=False); L, _, _ = batch([tr[i] for i in ix], lambda s, j: int(g.choice(len(s[1]), p=s[2][j]))); opt.zero_grad(); (-L.mean()).backward(); torch.nn.utils.clip_grad_norm_([th], 5.); [p.update(lr=rate * min(1, (t + 1) / 20) * (1 - t / (steps + 1))) for p in opt.param_groups]; opt.step(); seen.append(L.mean().item())
    E = torch.load(F0 + f"{out}_directions.pt"); E[name] = dict(D=(best[1] * sc).cpu()); torch.save(E, F0 + f"{out}_directions.pt"); print("kept step", best[2], "gain", round(best[0], 3), round(time.time() - t0), "s", flush=True); json.dump(dict(step=best[2], gain=best[0], lam=lam, steps=steps, init=init, src=src), open(f"{HERE}/results/phase3/{short(model)}/night/{out}_learn_{name.replace(' ', '_').replace(',', '')}.json", "w"))


if __name__ == "__main__": main(*sys.argv[1:])
