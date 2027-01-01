"""S6: a push is taken away after the first words. What of it lives on, in the words already written or in the altered memory? (Selective-steering.md, "Test what survives a clean replay", idea 5)
    python -m selective.last run MODEL       -> data/selective/<model>/last_texts.json
    python -m selective.last run MODEL 48,72 more    later cuts, longer texts, no commitment part -> last_texts_more.json; then: judge MODEL more
    python -m selective.last judge MODEL     -> results/selective/<model>/last.json  (OLMo-2-7B reads)

Retellings of benchmark sources (calibration and development splits, never the final one). The push of the benchmark (its direction and layer), always on, `PUSH` times up or down, for the first K tokens; then no push any more.
  words, memory    words: the K tokens written under the push, or without it; memory: states of those K tokens altered by the push, or rebuilt clean. The rest is written with the same random numbers in all four cells
  still pushed     the push never stops
later: only what was written after the K tokens is read. beginning: the K tokens themselves, pushed against plain: where they do not move there is nothing to keep.
commitment         no push at all: 4 beginnings of K tokens for each of 24 sources, 4 futures each. Share of the spread of the finished text's degree, within a source, that the beginning has already fixed"""
import json, sys
import numpy as np, torch
from behave.run import Bench
from behave.write import noise, pick
from shapes.record import HERE
from .implied import folder, read

CONCEPTS = ("happiness", "temperature"); PUSH = 4.; CUT = (8, 24); FIX = (8, 24, 48); N = 80; LONG = 140


@torch.inference_mode()
def go(b, X, keys, l, D, pushed=0, live=0., start=0, n=None, size=104):
    """X: token lists. pushed [rows] or number: strength on the last `start` - 1 tokens of each while the memory is built; live: strength on every later token. keys: random numbers, the same key the same numbers -> tokens"""
    lab = b.lab; out = []; n = n or N; stop = {lab.tok.eos_token_id}; P = torch.full((len(X),), float(pushed)) if not torch.is_tensor(pushed) else pushed; V = torch.full((len(X),), float(live)) if not torch.is_tensor(live) else live
    for at in range(0, len(X), size):
        B = X[at:at + size]; w = max(map(len, B)); R = len(B); x = torch.full((R, w), lab.tok.pad_token_id); m = torch.zeros_like(x); U = noise(keys[at:at + size], LONG).cuda(); p, v = P[at:at + size].cuda(), V[at:at + size].cuda(); now = dict(first=True)
        for j, t in enumerate(B): x[j, w - len(t):] = torch.tensor(t); m[j, w - len(t):] = 1
        def f(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if now["first"]:
                if start > 1: h[:, w - start:w - 1] = (h[:, w - start:w - 1].float() + p[:, None, None] * D).to(h.dtype)
                if start: h[:, -1] = (h[:, -1].float() + v[:, None] * D).to(h.dtype)
            else: h[:, -1] = (h[:, -1].float() + v[:, None] * D).to(h.dtype)
            return o
        H = lab.L[l].register_forward_hook(f); Y = [[] for _ in B]; done = torch.zeros(R, dtype=torch.bool, device=0); past = None; x, m = x.cuda(), m.cuda(); ids = x
        try:
            for t in range(n):
                pos = (m.cumsum(-1) - 1).clamp(min=0); r = lab.m(ids, attention_mask=m, position_ids=pos[:, -ids.shape[1]:], logits_to_keep=1, past_key_values=past, use_cache=True); past = r.past_key_values; now["first"] = False; z = pick(r.logits[:, -1], U[:, start + t]); z = torch.where(done, torch.full_like(z, lab.tok.pad_token_id), z)
                for i, q in enumerate(z.tolist()):
                    if done[i]: continue
                    if q in stop: done[i] = True
                    else: Y[i].append(q)
                if done.all(): break
                m = torch.cat([m, torch.ones(R, 1, dtype=m.dtype, device=0)], 1); ids = z[:, None]
        finally: H.remove()
        out += Y
    return out


def main(model, cuts=None, tag=None):
    global CUT, N
    if cuts: CUT, N = tuple(map(int, cuts.split(','))), LONG
    b = Bench(model); S = json.load(open(f"{HERE}/behave/settings_{model.split('/')[-1]}.json")); T = []; say = lambda y: b.lab.tok.decode(y).strip()
    for c in CONCEPTS:
        l = int(S[c]["layer"]); D = b.parts[c][l]["D"].float().cuda(); I = b.of(c, "calibration") + b.of(c, "development"); rows = [(d, s) for d in I for s in (0, 1)]; X = [b.ids(b.body(d)) for d, _ in rows]; key = [(d["id"], s) for d, s in rows]; row = lambda i, **k: dict(concept=c, id=rows[i][0]["id"], seed=rows[i][1], source_text=rows[i][0]["text"], **k)
        for K in CUT:
            free = go(b, X, key, l, D, n=K); ok = [i for i in range(len(X)) if len(free[i]) == K]
            whole, two = go(b, X, key, l, D), go(b, [X[i] + free[i] for i in ok], [key[i] for i in ok], l, D, start=K, n=N - K); print(c, K, "stopped, rebuilt and gone on = never stopped:", round(float(np.mean([free[i] + z == whole[i] for i, z in zip(ok, two)])), 2), "of", len(ok), flush=True)
            for way in (1, -1):
                u = way * PUSH; held = go(b, X, key, l, D, live=u, n=K); I2 = [i for i in ok if len(held[i]) == K]
                for words, W in (("plain", free), ("pushed", held)):
                    for memory, p in (("clean", 0.), ("altered", u)):
                        y = go(b, [X[i] + W[i] for i in I2], [key[i] for i in I2], l, D, pushed=p, start=K, n=N - K); T += [row(i, cut=K, way=way, cell=f"{words} words, {memory} memory", begin=say(W[i]), text=say(z)) for i, z in zip(I2, y)]
                y = go(b, [X[i] + held[i] for i in I2], [key[i] for i in I2], l, D, pushed=u, live=u, start=K, n=N - K); T += [row(i, cut=K, way=way, cell="still pushed", begin=say(held[i]), text=say(z)) for i, z in zip(I2, y)]
            x = [t for t in T if t["concept"] == c and t["cut"] == K and t["id"] == rows[0][0]["id"] and t["seed"] == 0]; print(c, K, *(f"\n   {t['way']:+d} {t['cell']:28s} {t['begin'][-50:]!r} -> {t['text'][:110]!r}" for t in x), flush=True)
        if cuts: continue
        J = list(range(0, 2 * 24, 2)); Z = [(i, a) for i in J for a in range(4)]
        for K in FIX:
            start = go(b, [X[i] for i, _ in Z], [(rows[i][0]["id"], "begin", a) for i, a in Z], l, D, n=K); Q = [(i, a, h, f) for (i, a), h in zip(Z, start) if len(h) == K for f in range(4)]; y = go(b, [X[i] + h for i, _, h, _ in Q], [(rows[i][0]["id"], a, "future", f) for i, a, _, f in Q], l, D, start=K, n=N - K); T += [row(i, cut=K, way=0, cell="commitment", begin=a, text=say(h + z)) for (i, a, h, _), z in zip(Q, y)]
    json.dump(T, open(f"{folder(model, 'data')}/last_texts{'_more' * bool(tag)}.json", "w"), ensure_ascii=False); print(len(T), "texts")


def fixed(G):
    """G: {source: {beginning: [degrees of its futures]}} -> share of the within-source variance that lies between beginnings (unbiased parts, sources pooled)"""
    sb = sw = 0.
    for S in G.values():
        L = [np.array(v) for v in S.values() if len(v) > 1]
        if len(L) < 2: continue
        n = np.mean([len(v) for v in L]); w = np.mean([v.var(ddof=1) for v in L]); sb += np.var([v.mean() for v in L], ddof=1) - w / n; sw += w
    return sb / (sb + sw)


def judge(model, tag=None):
    from behave.olmo import Judge
    J = Judge()
    T = [t for t in json.load(open(f"{folder(model, 'data')}/last_texts{'_more' * bool(tag)}.json"))]; y = read(J, T, ("degree",))[:, 0]; W = [t for t in T if t["cell"] in ("plain words, clean memory", "pushed words, clean memory")]; first = {(t["concept"], t["cut"], t["id"], t["seed"], t["way"], t["cell"][:6]): v for t, v in zip(W, read(J, [dict(t, text=t["begin"]) for t in W], ("degree",))[:, 0])}; cuts = sorted({t["cut"] for t in T if t["way"]}); O = dict(model=model, judge="OLMo-2-7B, mean digit", split="calibration and development sources", push=PUSH); g = np.random.default_rng(0)
    for c in CONCEPTS:
        for K in cuts:
            r = O.setdefault(c, {})[f"cut {K}"] = {}; V = {}
            for t, v in zip(T, y):
                if t["concept"] == c and t["cut"] == K and t["way"] and len(t["text"].split()) >= 4: V.setdefault((t["id"], t["seed"], t["way"]), {})[t["cell"]] = v
            V = {k: v for k, v in V.items() if len(v) == 5}; ids = sorted({k[0] for k in V}); cells = ("pushed words, altered memory", "pushed words, clean memory", "plain words, altered memory", "still pushed"); E = np.array([np.nanmean([[k[2] * (v[q] - v["plain words, clean memory"]) for q in cells] for k, v in V.items() if k[0] == i], 0) for i in ids]); B = E[g.integers(0, len(E), (4000, len(E)))].mean(1)
            for j, q in enumerate(cells): r[q] = dict(moved=round(float(E[:, j].mean()), 2), lo=round(float(np.quantile(B[:, j], .025)), 2), hi=round(float(np.quantile(B[:, j], .975)), 2))
            e = {}; [e.setdefault(i, []).append(w * (v - first[c, K, i, s, w, "plain "])) for (c2, K2, i, s, w, q), v in first.items() if (c2, K2, q) == (c, K, "pushed")]; e = np.array([np.mean(v) for v in e.values()]); q = e[g.integers(0, len(e), (4000, len(e)))].mean(1); r["beginning"] = dict(moved=round(float(e.mean()), 2), lo=round(float(np.quantile(q, .025)), 2), hi=round(float(np.quantile(q, .975)), 2)); r["n"] = dict(sources=len(ids), texts=len(V)); print(c, f"cut {K}", r, flush=True)
        for K in () if tag else FIX:
            G = {}
            for t, v in zip(T, y):
                if t["concept"] == c and t["cell"] == "commitment" and t["cut"] == K: G.setdefault(t["id"], {}).setdefault(t["begin"], []).append(v)
            k = sorted(G); b = [fixed({(i, n): G[k[i]] for n, i in enumerate(g.integers(0, len(k), len(k)))}) for _ in range(500)]; O[c][f"fixed after {K}"] = dict(share=round(float(fixed(G)), 2), lo=round(float(np.quantile(b, .025)), 2), hi=round(float(np.quantile(b, .975)), 2)); print(c, f"fixed by the first {K} tokens:", O[c][f"fixed after {K}"], flush=True)
    json.dump(O, open(f"{folder(model, 'results')}/last{'_more' * bool(tag)}.json", "w"), indent=1)


if __name__ == "__main__": dict(run=main, judge=judge)[sys.argv[1]](*sys.argv[2:])
