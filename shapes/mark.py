"""The open end of section 5: every word has a strong mark of its own beside its place on the shape, "which nobody can know for a word left out". Can its EMBEDDING tell?
    python -m shapes.mark MODEL [--concepts ...]     -> results/mark_<model>.json      (MODEL `nano`: Mistral 5 Nano through nano_model.py, the card free)

About 1,500 ordinary words are put into the same sentences ("Anna from Paris got married in bridge"). A ridge map learns from them, and from the values that are not left out, how the state of a word in this place follows from its
embedding. For every step (March -> April) both values are left out of everything that is fitted; only their NAMES are used, as with the J++ lens.
  told+map     h + gain (map(April) - map(March)), told which value stands there
  read+map     the same, the value is read: the one whose predicted state is nearest to h
  read+both    the value read like this, then a step along the curve (follow.py) and the part of map(April) - map(March) that the curve does not hold
  ordinary     the map learned from the ordinary words alone, no other value of the concept either (told)
  shuffled     the map with the embeddings mixed up (told): has to fail
predicted: how near the predicted difference April - March comes to the true one (cosine), against `curve` (the difference of two points of the curve) and `table` (the mean difference of the other steps)"""
import argparse, json, os, random
import torch
from .follow import basis, solve
from .record import HERE
from .steer import TASK, TASK2, Bench, Lab, better
from .steer_names import CITIES, NAMES

N, SENT = 1500, 3


def pool(lab, avoid):
    """frequent words of one token"""
    from wordfreq import top_n_list
    W = [w for w in top_n_list("en", 12000)[150:] if w.isalpha() and len(w) > 2 and w not in avoid and w.capitalize() not in avoid]; out = []
    for w in W:
        t = lab.tok.encode(" " + w, add_special_tokens=False)
        if len(t) == 1: out.append((w, t[0]))
        if len(out) == N: break
    return out


def go(lab, name):
    B = Bench(lab, name); c, H, src, nxt, V = B.c, B.H, B.src, B.nxt, B.V; W = pool(lab, {*c.values, *(v.lower() for v in c.values)}); ops = {**TASK, **TASK2}[name][0][:5]; E = lab.embeddings(); enc = B.enc; r = random.Random(0); head = enc(lab.head); P = []
    for w, t in W:
        for j in range(SENT): a = head + enc(f"{r.choice(NAMES)} from {r.choice(CITIES)} {ops[r.randrange(5)]}") + [t]; P.append((a + enc(".")[:1], len(a) - 1, range(len(head), len(a)), 0, 0))
    n = len(P) if hasattr(lab, "many") else 400; S = torch.cat([lab.run(P[i:i + n], states=True)[:, B.layers] for i in range(0, len(P), n)]); S = S.view(len(W), SENT, *S.shape[1:]).mean(1); ew = E[[t for _, t in W]].double(); tv = [enc(" " + v) for v in c.values]; ev = torch.stack([E[t].double().mean(0) for t in tv]); many = [v for v, t in zip(c.values, tv) if len(t) > 1]; C = {l: H[:, :, l].double().mean(0) for l in B.layers}; M = {}; near = {}

    def maps(l, out, how):
        """predicted state [values, width], the values in `out` unknown"""
        k = (l, tuple(out), how)
        if k not in M:
            i = B.layers.index(l); keep = [v for v in range(V) if v not in out]; x, y = ew, S[:, i].double()
            if how == "shuffled": x = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0)).cuda()]
            if how == "map": x, y = torch.cat([x] + [ev[keep]] * 10), torch.cat([y] + [C[l][keep]] * 10)             # the other values count ten times: they are few and alike
            f, _ = solve(x, y, .1); M[k] = f(ev)
        return M[k]

    def place(l, out):                                      # which value stands here? the nearest predicted state, in directions in which the values differ
        p = maps(l, out, "map"); U = torch.linalg.svd(p - p.mean(0), full_matrices=False)[2][:min(V - 1, 12)]; return lambda h: torch.cdist(h.double() @ U.T, p @ U.T).argmin(1)

    def curve(l, out, order):
        keep = [v for v in range(V) if v not in out]; s = torch.tensor([c.coord[v] for v in range(V)], device=0).double(); _, W_ = solve(basis(c, s[keep], order), C[l][keep], 1e-3); return basis(c, s, order) @ W_

    def make(kind, l, k, o):
        out = (o, nxt(o)); p = maps(l, out, {"ordinary": "ordinary", "shuffled": "shuffled"}.get(kind, "map")); d = torch.stack([p[nxt(v) if nxt(v) < V else V - 1] - p[v] for v in range(V)])
        if kind == "read+both": q = curve(l, out, 3 if c.cyclic else 2); u = torch.stack([q[nxt(v) if nxt(v) < V else V - 1] - q[v] for v in range(V)]); Q = torch.linalg.qr(torch.linalg.svd(q - q.mean(0), full_matrices=False)[2][:6 if c.cyclic else 2].T)[0]; d = u + d - (d @ Q) @ Q.T
        w = place(l, out) if kind.startswith("read") else None; return lambda h, v: h + k * d[w(h) if w else v].to(h)

    def whole(kind, l, k):
        X = {o: make(kind, l, k, o) for o in src}

        def edit(h, v):
            z = h.clone()
            for o in v.unique().tolist(): i = v == o; z[i] = X[o](h[i], v[i])
            return z
        return edit
    del E; R = dict(words=len(W), several_tokens=many, predicted={}, reader={})
    for l in B.layers:
        cos = {k: [] for k in ("map", "ordinary", "shuffled", "curve", "table")}; hit = []
        for o in src:
            out = (o, nxt(o)); t = C[l][nxt(o)] - C[l][o]; f = lambda d: torch.cosine_similarity(d, t, 0).item(); q = curve(l, out, 3 if c.cyclic else 2); rest = [v for v in src if v not in out and nxt(v) not in out]
            for h in ("map", "ordinary", "shuffled"): p = maps(l, out, h); cos[h].append(f(p[nxt(o)] - p[o]))
            cos["curve"].append(f(q[nxt(o)] - q[o])); cos["table"].append(f(torch.stack([C[l][nxt(v)] - C[l][v] for v in rest]).mean(0))); hit.append((place(l, out)(H[:, o, l]) == o).double().mean().item())
        R["predicted"][l] = {k: round(sum(v) / len(v), 3) for k, v in cos.items()}; R["reader"][l] = round(sum(hit) / len(hit), 3)
    print(f"\n{name}: {len(W)} ordinary words; the true step, predicted without both values, cosine by layer: " + " | ".join(f"L{l} " + " ".join(f"{k} {v:.2f}" for k, v in p.items()) + f" reads an unseen value right {R['reader'][l]:.2f}" for l, p in R["predicted"].items()), flush=True)
    K = [(kind, l, k) for kind in ("told+map", "read+map", "read+both", "ordinary", "shuffled") for l in B.layers for k in ((1, 1.5, 2) if hasattr(lab, "many") else (1, 1.5, 2, 3, 5))]; best = {}
    for s, (kind, l, k) in zip(B.judge_many("val", [(l, whole(kind, l, k), False) for kind, l, k in K]), K):
        if kind not in best or better((s,)) > better(best[kind]): best[kind] = (s, l, k)
    best["nothing"] = (None, B.layers[0], 0)
    for (kind, (_, l, k)), r in zip(best.items(), B.judge_many("test", [(l, whole(kind, l, k) if k else lambda h, v: h, False) for kind, (_, l, k) in best.items()])):
        R[kind] = dict(r, layer=l, knob=k); print(f"{name:12s} {kind:10s} L{l:<2d} {k:<4g} reach {r['reach']:5.2f} kept {r['kept']:.2f} clean {r['clean']:5.2f}", flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); nano = a.model == "nano"; a.model = "Mistral-5-Nano" if nano else a.model
    if nano: from .nano_edit import NanoLab; lab = NanoLab((1, 2, 4, 7))      # the first blocks: further up a state of Nano is no longer a linear image of the word
    else: lab = Lab(a.model)
    f = f"{HERE}/results/mark_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}; print(a.model)
    if nano: lab.load([p for n in a.concepts.split(",") for part, k in (("fit", 30), ("val", 3), ("test", 16)) for p in lab.prompts(n, part, k)])
    for n in a.concepts.split(","): O[n] = go(lab, n); json.dump(O, open(f, "w"), indent=1)
