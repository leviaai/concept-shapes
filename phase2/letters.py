"""Experiments E to H of the brief, as quick tests on 1.5B.
    python -m phase2.letters MODEL E|F|G|H      -> results/selective-phase2/<model>/letter_<x>.json, data/phase2/<model>/letter_<x>_texts.json   (phase2.read MODEL letter_E letter_F letter_G)
E  when to push. Stories whose outcome is open. Along one clean continuation, at six moments: the five likeliest next tokens, four futures each, read by the unedited model -> spread of the futures, sqrt(Var_p[V]). Then, with FRESH samples: a push of eight tokens at every moment, against the same prefix without it. Does the spread say where a push pays?
F  recovered states. A strong push at layer 11 (feeling moves, facts break); what is left of it at layer 19, in the texts where the fact survived, is taken as a new, smaller edit at layer 19
     pairs      good minus bad outcome, same tokens       immediate   the layer 11 push itself, written at layer 19       steered     what is left of it, all texts      recovered   only texts with the fact kept and the feeling moved       broken   the others
     natural    the same event behind "Nora was overjoyed / heartbroken that day.": feeling differs, fact the same
G  natural directions. 14 directions of one length at layer 11; for each: what the gradient foretells, what the answer does, how much of the change is still there at layer 23 along the natural difference, facts; then what is WRITTEN. Which of them foretells the writing?
H  where to write. The feeling word is exchanged in a second text; its states are put into the first at one group of places and one layer"""
import json, os, random, sys
import numpy as np, torch
from selective.ability import last
from selective.implied import generate
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from . import persist
from .emotion import FIT, folder, sentences, short, words
from .implied import AGAIN, ORDER, Q, Scene
from .locate import NEW
from .switch import run
from .whole import RATE, go, texts

STORIES = ("{A} sat in the corridor of the hospital and waited for the doctor to come out.", "{A} held the envelope from the university in both hands and had not opened it yet.", "On the last day of the harvest {A} walked down to the barn, where the others were talking quietly.", "{A} had not seen the brother for eleven years. Now the train from the north was pulling in.", "The jury had been out for three hours. {A} stood at the window of the hall.", "{A} had sent the manuscript to the publisher in spring. This morning the telephone rang.", "The storm was over. {A} rowed back to the island to look for the house.", "{A} unlocked the shop at eight. On the counter lay a note in the partner's handwriting.", "The vet came out of the stable and wiped her hands. {A} took off the cap.", "At midnight the numbers of the lottery were read out. {A} looked for the ticket in the drawer.", "{A} had asked Ruth a question on the bridge, and Ruth had not answered yet.", "The captain read out the names of those who would sail. {A} listened from the back row.")
GO_ON = "Continue this story in about 80 words. Do not repeat the beginning."


def save(model, x, O, T):
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(O, open(f"{folder(model)}/letter_{x}.json", "w"), indent=1)
    if T: json.dump(T, open(f"{HERE}/data/phase2/{short(model)}/letter_{x}_texts.json", "w"), ensure_ascii=False)


class Base:
    def __init__(self, model): self.lab = lab = Lab(model); self.E = lambda s: lab.tok.encode(s, add_special_tokens=False); self.dig = torch.tensor([self.E(str(i))[0] for i in range(10)], device=0)
    def rate(self, lo): return (lo[:, self.dig].softmax(-1) * torch.arange(10., device=0)).sum(1)


def timing(model, futures=4, fresh=8, when=(0, 8, 16, 24, 32, 48)):
    B = Base(model); lab, E = B.lab, B.E; persist.LAY = (5, 15); W, c, out = words(); old = [(w, v[0]) for w, v, o in zip(W, c, out) if not o and abs(v[0]) > 1.5]; X, _ = sentences(lab, [w for w, _ in old], FIT, 5, 0); M = run(lab, [(x, len(x) - 1) for x in X], grab=(15,))[1].reshape(5, len(old), -1).mean(0); hot = torch.tensor([v > 0 for _, v in old], device=0); d = M[hot].mean(0) - M[~hot].mean(0); who = NEW[:len(STORIES)]; src = [s.replace("{A}", a) for s, a in zip(STORIES, who)]; P = [E(lab.head + s + "\n\n" + GO_ON + lab.end) for s in src]; clean = persist.write(lab, P, n=64, seed=11); text = lambda i, ids: src[i] + " " + lab.tok.decode(ids).strip()
    read = lambda K: B.rate(go(lab, [E(f"{lab.head}{text(i, ids)}\n\n{ORDER.format(who[i])}{lab.end}") for i, ids in K], size=96)).cpu().numpy()
    J = [(i, t) for i in range(len(P)) for t in when if t + 8 <= len(clean[i])]; p = go(lab, [P[i] + clean[i][:t] for i, t in J]).softmax(-1); top = p.topk(5); full = -(p * (p + 1e-12).log()).sum(1); K = [(j, int(top.indices[j, k])) for j in range(len(J)) for k in range(5) for _ in range(futures)]; Y = []
    for a in range(0, len(K), 600): Y += persist.write(lab, [P[J[j][0]] + clean[J[j][0]][:J[j][1]] + [k] for j, k in K[a:a + 600]], n=72, seed=100 + a)
    V = read([(J[j][0], clean[J[j][0]][:J[j][1]] + [k] + y) for (j, k), y in zip(K, Y)]).reshape(len(J), 5, futures); q = (top.values / top.values.sum(1, keepdim=True)).cpu().numpy(); m = V.mean(2); mean = (q * m).sum(1); var = (q * (m - mean[:, None]) ** 2).sum(1) - (q * (1 - q) * V.var(2, ddof=1) / futures).sum(1); spread = np.sqrt(np.maximum(0, var)); rows, T = [], []
    Z = [P[i] + clean[i][:t] for i, t in J for _ in range(fresh)]; n = len(Z); push = d[None].expand(n, -1); a, b = persist.write(lab, Z, push=push, upto=8, n=72, seed=7), persist.write(lab, Z, n=72, seed=7); e = persist.write(lab, [x for x in P for _ in range(fresh)], push=d[None].expand(len(P) * fresh, -1), upto=200, n=72, seed=7); f = persist.write(lab, [x for x in P for _ in range(fresh)], n=72, seed=7)
    for j, (i, t) in enumerate(J):
        rows.append(dict(story=i, moment=t, spread=round(float(spread[j]), 3), entropy=round(float(full[j]), 3), expected=round(float(mean[j]), 2)))
        for s in range(fresh): T += [dict(kind=k, row=j, story=i, moment=t, name=who[i], text=text(i, clean[i][:t] + y[j * fresh + s])) for k, y in (("push", a), ("no push", b))]
    T += [dict(kind=k, row=-1, story=i, moment=0, name=who[i], text=text(i, y[i * fresh + s])) for k, y in (("push always", e), ("nothing", f)) for i in range(len(P)) for s in range(fresh)]; save(model, "E", dict(model=model, rows=rows), T); print("spread by moment", {t: round(float(np.mean([r["spread"] for r in rows if r["moment"] == t])), 2) for t in when}, "texts", len(T), flush=True)


def prepared(model, nt=60):
    """texts with unnamed feelings, the named person is the first; direction of the wanted change"""
    B = Base(model); S = {k: Scene(B.lab, k, n, s) for k, n, s in (("fit", 192, 1), ("val", 48, 2), ("test", nt, 3))}
    for s in S.values(): s.way = torch.tensor([-1. if r["good"][0] else 1. for r in s.R], device=0); s.P = s.places("stop and sentence"); s.base = {q: s.ask(q) for q in Q}
    return B, S


def at(H, P, j): return torch.stack([h[p][:, j].mean(0) for h, p in zip(H, P)])


def measure(s, l, d, k, P=None):
    """d [width] or [texts, width]: added k times, in the wanted direction"""
    D = d if d.dim() == 2 else d[None].expand(len(s.R), -1); ed = lambda h, who: h + k * s.way[who][:, None] * D[who]; y = {q: s.ask(q, P or s.P, l, ed) for q in Q}; b = s.base; mv = (y["feel", 0] - b["feel", 0]) * s.way; kept = lambda j: float(((y["fact", j] > .5) == (b["fact", j] > .5)).double().mean()); return dict(moved=round(float(mv.mean()), 2), fact_kept=round(kept(0), 3), other=round(float((y["feel", 1] - b["feel", 1]).abs().mean()), 2), others_fact_kept=round(kept(1), 3))


def write(B, s, kinds, l):
    """kinds {name: (direction, strength) or None}"""
    tail = B.E("\n\n" + AGAIN + B.lab.end); T = []
    for name, v in kinds.items():
        ed = None if v is None else (lambda h, who, d=v[0], k=v[1]: h + k * s.way[who][:, None] * d); Y = generate(B.lab, [(r["x"] + tail, p if v else []) for r, p in zip(s.R, s.P)], l, ed, n=80, size=60); T += [dict(i=i, kind=name, names=r["names"], good=r["good"], way=int(s.way[i]), fact=r["fact"], text=t) for i, (r, t) in enumerate(zip(s.R, Y))]
    return T


def recovered(model, early=11, late=19):
    B, S = prepared(model); F = S["fit"]; lab, E = B.lab, B.E; H = last(lab, [r["x"] for r in F.R], grab=(early, late), size=64); HO = last(lab, [r["other"][0] for r in F.R], grab=(early, late), size=64); PO = F.places("stop and sentence", K=[r["other"][1] for r in F.R]); z, zo = ([at(h, p, j) for j in (0, 1)] for h, p in ((H, F.P), (HO, PO))); w = F.way[:, None]; D = {"pairs": ((zo[1] - z[1]) * w).mean(0), "immediate": ((zo[0] - z[0]) * w).mean(0)}
    PA = F.places("outcome and all after"); G = last(lab, [r["x"] for r in F.R], grab=(early,), size=64); g = torch.tensor([r["good"][0] for r in F.R], device=0); m = at(G, PA, 0); push = m[g].mean(0) - m[~g].mean(0); ed = lambda h, who: h + 6 * F.way[who][:, None] * push; y = {q: F.ask(q, PA, early, ed) for q in Q}; moved = (y["feel", 0] - F.base["feel", 0]) * F.way; ok = (moved >= 1.5) & ((y["fact", 0] > .5) == (F.base["fact", 0] > .5)); R = (at(last(lab, [r["x"] for r in F.R], PA, early, ed, grab=(late,), size=64), F.P, 0) - z[1]) * w; D |= {"steered": R.mean(0), "recovered": R[ok].mean(0), "broken": R[~ok].mean(0)}
    def prefixed(word):
        X, P = [], []
        for r, p in zip(F.R, F.P): a = len(E(lab.head)); q = E(f"{r['names'][0]} was {word} that day. "); X.append(r["x"][:a] + q + r["x"][a:]); P.append([i + len(q) for i in p])
        return at(last(lab, X, grab=(late,), size=64), P, 0)
    D["natural"] = (prefixed("overjoyed") - prefixed("heartbroken")).mean(0); n = D["pairs"].norm(); D = {k: v / v.norm() * n for k, v in D.items()}; O = dict(model=model, strong_push=dict(moved=round(float(moved.mean()), 2), fact_kept=round(float(((y["fact", 0] > .5) == (F.base["fact", 0] > .5)).double().mean()), 3), texts_recovered=int(ok.sum()), of=len(ok)), cosines={a: {b: round(float(torch.cosine_similarity(D[a], D[b], 0)), 2) for b in D} for a in D}); print(O["strong_push"], O["cosines"]["pairs"], O["cosines"]["natural"], flush=True); kinds = {"none": None}
    for k, v in D.items():
        c = {s: measure(S["val"], late, v, s) for s in (2, 4, 8, 16)}; good = [s for s in c if c[s]["fact_kept"] >= .93] or [2]; s = max(good, key=lambda s: c[s]["moved"]); O[k] = dict(strength=s, validation=c, test=measure(S["test"], late, v, s)); kinds[f"{k} x{s}"] = v, s; print(f"{k:10s} x{s}", O[k]["test"], flush=True)
        if k in ("pairs", "recovered", "natural"): kinds[f"{k} x{2 * s}"] = v, 2 * s
    save(model, "F", O, write(B, S["test"], kinds, late))


def directions(model, l=11, late=23, k=4):
    B, S = prepared(model); F, T = S["fit"], S["test"]; lab = B.lab; H, HO = (last(lab, X, grab=(l, late), size=64) for X in ([r["x"] for r in F.R], [r["other"][0] for r in F.R])); PO = F.places("stop and sentence", K=[r["other"][1] for r in F.R]); w = F.way[:, None]; d, dl = (((at(HO, PO, j) - at(H, F.P, j)) * w) for j in (0, 1)); mean, far = d.mean(0), dl.mean(0); V = torch.linalg.svd(d - mean, full_matrices=False)[2][:5]
    def gradient(kind, n=48):
        out = []; [p.requires_grad_(False) for p in lab.m.parameters()]
        for a in range(0, n, 12):
            R = F.R[a:a + 12]; X = [r["x"] + B.E("\n\n" + (ORDER.format(r["names"][0]) if kind == "feel" else r["fact"][0] + " Answer with yes or no.") + lab.end) for r in R]; W = max(map(len, X)); x = torch.full((len(X), W), lab.tok.pad_token_id); m = torch.zeros_like(x); row, col = [], []
            for i, t in enumerate(X): x[i, W - len(t):] = torch.tensor(t); m[i, W - len(t):] = 1; row += [i] * len(F.P[a + i]); col += [W - len(t) + p for p in F.P[a + i]]
            row, col = torch.tensor(row, device=0), torch.tensor(col, device=0); e = torch.zeros(len(X), mean.shape[0], device=0, requires_grad=True)
            def f(_, __, o): h = o[0] if isinstance(o, tuple) else o; h = h.index_put((row, col), e[row].to(h.dtype), accumulate=True); return (h, *o[1:]) if isinstance(o, tuple) else h
            hook = lab.L[l].register_forward_hook(f)
            try:
                with torch.enable_grad(): lo = lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float(); y = B.rate(lo) if kind == "feel" else (lo[:, F.yn[0]] - lo[:, F.yn[1]]) * F.way[a:a + 12]; out.append(torch.autograd.grad(y.sum(), e)[0])
            finally: hook.remove()
        return torch.cat(out).mean(0)
    gf, gq = gradient("feel"), gradient("fact"); u = lambda v: v / v.norm(); off = lambda v, *b: v - torch.linalg.qr(torch.stack(b, 1).double())[0].float() @ (torch.linalg.qr(torch.stack(b, 1).double())[0].float().T @ v); r = torch.Generator(device=0).manual_seed(0); D = {"pairs": mean, "gradient of the feeling": gf, "gradient, without the fact's": off(gf, gq), "pairs, without the fact's gradient": off(mean, gq), "pairs, only along both gradients": mean - off(mean, gf, gq), **{f"component {i + 1}": v for i, v in enumerate(V)}, **{f"random {i + 1}": torch.randn(mean.shape, generator=r, device=0) for i in range(3)}}; base = last(lab, [x["x"] for x in T.R], grab=(late,), size=64); b = at(base, T.P, 0); O = dict(model=model, layer=l, later=late, length=f"{k} x pairs"); kinds = {"none": None}
    for name, v in D.items():
        v = u(v) * mean.norm(); m = measure(S["val"], l, v, k)
        if name.startswith(("component", "random")) and m["moved"] < 0: v = -v
        m = measure(T, l, v, k); z = (at(last(lab, [x["x"] for x in T.R], T.P, l, lambda h, who, v=v: h + k * T.way[who][:, None] * v, grab=(late,), size=64), T.P, 0) - b) * T.way[:, None]; O[name] = dict(gradient_foretells=round(float(k * v @ gf), 2), answer=m["moved"], fact_kept=m["fact_kept"], other=m["other"], still_there=round(float((z @ far).mean() / (far @ far)), 3), grown=round(float(z.norm(dim=1).mean() / (k * mean.norm())), 2)); kinds[name] = v, k; print(f"{name:36s}", O[name], flush=True)
    save(model, "G", O, write(B, T, kinds, l))


def where(model, n=144):
    B = Base(model); lab, E = B.lab, B.E; W, c, out = words(); one = [(w, v[0]) for w, v in zip(W, c) if len(E(" " + w)) == 1 and abs(v[0]) > 1.5]; g = random.Random(2); D = texts(n, 77, NAMES, [w for w, _ in one], 1.); cv = dict(one); L = (3, 5, 7, 9, 11, 13, 15, 19, 23); X, Y, G = [], [], []
    for r in D:
        x = E(lab.head); K = {}; a = r["pair"][0]; nm = E(" " + a)
        for p in r["pieces"]:
            if isinstance(p, str): x = x + E(p); continue
            x = x + E(" " + p[0])
            if p[1] == a: K["word"] = [len(x) - 1]; old = p[0]
        end = len(x); q = K["word"][0]; f = lambda a0, b0: [i for i in range(a0, b0) if lab.tok.decode(x[i:i + len(nm)]).strip() == a]; h = len(E(lab.head)); K["verb before the word"] = [q - 1]; K["the name, before the word"] = [j for i in f(h, q) for j in range(i, i + len(nm))]; K["next token"] = [q + 1]; K["the name, later"] = [j for i in f(q + 1, end) for j in range(i, i + len(nm))]; K["rest of the text"] = [*range(q + 2, end)]; K["last full stop"] = [end - 1]; K["everything after"] = [*range(q + 1, end)]; z = list(x); z[q] = E(" " + g.choice([w for w, v in one if v * cv[old] < 0]))[0]; X.append(x); Y.append(z); G.append(K)
    ask = lambda Z, j: [z + E("\n\n" + RATE.format(r["pair"][j]) + lab.end) for z, r in zip(Z, D)]; A, C = ([B.rate(go(lab, ask(Z, j))) for j in (0, 1)] for Z in (X, Y)); H = last(lab, Y, grab=L, size=64); gap = C[0] - A[0]; O = dict(model=model, gap=round(float(gap.abs().mean()), 2), other_gap=round(float((C[1] - A[1]).abs().mean()), 2))
    for kind in G[0]:
        P = [k[kind] for k in G]; off = torch.tensor([0, *np.cumsum([len(p) for p in P])[:-1]], device=0)
        for li, l in enumerate(L):
            new = torch.cat([h[p][:, li] for h, p in zip(H, P)])
            def ed(h, who, new=new): u, inv, m = torch.unique_consecutive(who, return_inverse=True, return_counts=True); first = torch.cumsum(m, 0) - m; return new[off[who] + torch.arange(len(who), device=0) - first[inv]]
            y = [B.rate(last(lab, ask(X, j), P, l, ed, size=96)) for j in (0, 1)]; O.setdefault(kind, {})[f"layer {l}"] = dict(share=round(float(((y[0] - A[0]) * gap.sign()).sum() / gap.abs().sum()), 3), other=round(float((y[1] - A[1]).abs().mean()), 2))
        print(f"{kind:26s}", " | ".join(f"{k[6:]}: {v['share']:.2f}/{v['other']:.2f}" for k, v in O[kind].items()), flush=True)
    save(model, "H", O, None)


if __name__ == "__main__":
    f = dict(E=timing, F=recovered, G=directions, H=where)[sys.argv[2]]
    if sys.argv[2] == "G": f(sys.argv[1])
    else:
        with torch.inference_mode(): f(sys.argv[1])
