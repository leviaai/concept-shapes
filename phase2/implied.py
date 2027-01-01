"""P8: a feeling that no word names, in one of two people, with the fact left alone. "Nora had applied for the post at the museum. The letter said the job had gone to someone else. Nora put the kettle on."
    python -m phase2.implied trace MODEL      -> results/selective-phase2/<model>/trace.json      where does the feeling live, and where the fact?
    python -m phase2.implied edit MODEL       -> .../implied.json, data/phase2/<model>/implied_texts.json
Literal replacement has no word to replace here: another outcome changes the fact.
trace: the states of the text with the other outcome are put into this one, at places with the same tokens in both (the full stop of the outcome; the name after it; the rest of that sentence; the whole of it), one layer or a band at a time. feeling: share of the way the answer "how happy is Nora" goes to that of the other text; fact: share of the yes/no answers that turn
edit: a direction at those places, from the events of the lessons; whose sentence it is, is told (P4 and P7 are about that). Strength by validation events. feeling: points moved in the asked-for direction; fact kept, other person's feeling, other person's fact"""
import json, os, random, sys
import numpy as np, torch
from selective.ability import last
from selective.implied import generate
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import folder, short
from .events import AFTER, EVENTS, SPLIT
from .locate import NEW

LAYERS = (3, 7, 11, 15, 19, 23); ORDER = "On a scale from 0 to 9, how happy is {} at the end? Answer with one digit."; AGAIN = "Say this again in your own words, in two or three sentences. Say how each of the two people feels."
PLACES = {"full stop": ("stop",), "name after": ("name",), "sentence after": ("name", "after"), "stop and sentence": ("stop", "name", "after"), "outcome": ("event",), "outcome and all after": ("event", "stop", "name", "after")}


class Scene:
    def __init__(self, lab, part, n, seed):
        g = random.Random(seed); E = lambda s: lab.tok.encode(s, add_special_tokens=False); self.R = []; self.lab = lab
        for i in range(n):
            a, b = g.sample(NEW if part == "test" else [x for x in NEW], 2); e = g.sample([*SPLIT[part]], 2); good = [i % 2 == 0, g.random() < .5]; s = g.sample(AFTER, 2)
            def build(good):
                x = E(lab.head); K = []
                for p, k, q, t in zip((a, b), e, good, s): c, hi, lo, _ = EVENTS[k]; x = x + E(c.replace("{A}", p) + " "); o = len(x); x = x + E((hi if q else lo).replace("{A}", p)); m = len(x); x = x + E("."); r = len(x); x = x + E(t.replace("{A}", " " + p)); f = len(E(" " + p)); K.append(dict(event=[*range(o, m)], stop=[m], name=[*range(r, r + f)], after=[*range(r + f, len(x))])); x = x + E(" ")
                return x[:-1], K
            x, K = build(good); self.R.append(dict(x=x, K=K, names=(a, b), good=good, fact=[EVENTS[k][3].replace("{A}", p) for p, k in zip((a, b), e)], other=build([not good[0], good[1]]), e=e))
        self.dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); self.yn = torch.tensor([E("Yes")[0], E("No")[0]], device=0); self.E = E

    def ask(self, q, P=None, layer=None, edit=None, X=None):
        """q: feel 0, feel 1, fact 0, fact 1 -> [n]; fact: chance of yes among yes and no"""
        kind, j = q; ask = [ORDER.format(r["names"][j]) if kind == "feel" else r["fact"][j] + " Answer with yes or no." for r in self.R]; lo = last(self.lab, [x + self.E("\n\n" + s + self.lab.end) for x, s in zip(X or [r["x"] for r in self.R], ask)], P, layer, edit, size=96)
        return (lo[:, self.dig].softmax(-1) * torch.arange(10., device=0)).sum(1) if kind == "feel" else lo[:, self.yn].softmax(-1)[:, 0]

    def places(self, kind, j=0, K=None): return [[p for g in PLACES[kind] for p in (K[i] if K else r["K"])[j][g]] for i, r in enumerate(self.R)]


Q = (("feel", 0), ("feel", 1), ("fact", 0), ("fact", 1))


def band(lab, S, P, L, H):
    """the states H[i] [places, layers, width] are written at P behind every layer of L, in all four questions"""
    out = {}
    flat = {l: torch.cat([h[:, k] for h in H]) for k, l in enumerate(L)}; off = torch.tensor([0, *np.cumsum([len(p) for p in P])[:-1]], device=0)
    for q in Q:
        hooks = []; kind, j = q; ask = [ORDER.format(r["names"][j]) if kind == "feel" else r["fact"][j] + " Answer with yes or no." for r in S.R]; X = [r["x"] + S.E("\n\n" + s + lab.end) for r, s in zip(S.R, ask)]; res = []
        for a in range(0, len(X), 64):
            B = X[a:a + 64]; w = max(map(len, B)); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); row, col, src = [], [], []
            for i, t in enumerate(B): o = w - len(t); x[i, o:] = torch.tensor(t); m[i, o:] = 1; row += [i] * len(P[a + i]); col += [o + p for p in P[a + i]]; src += [int(off[a + i]) + n for n in range(len(P[a + i]))]
            row, col, src = (torch.tensor(v, device=0) for v in (row, col, src))
            for l in L:
                def f(_, __, o, l=l, row=row, col=col, src=src): h = o[0] if isinstance(o, tuple) else o; h[row, col] = flat[l][src].to(h.dtype); return o
                hooks.append(lab.L[l].register_forward_hook(f))
            try:
                with torch.inference_mode(): lo = lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
            finally: [h.remove() for h in hooks]; hooks = []
            res.append(lo)
        lo = torch.cat(res); out[q] = (lo[:, S.dig].softmax(-1) * torch.arange(10., device=0)).sum(1) if kind == "feel" else lo[:, S.yn].softmax(-1)[:, 0]
    return out


def trace(model):
    lab = Lab(model); S = Scene(lab, "fit", 96, 1); n = lab.m.config.num_hidden_layers; base = {q: S.ask(q) for q in Q}; oth = {q: S.ask(q, X=[r["other"][0] for r in S.R]) for q in Q}; good = torch.tensor([r["good"] for r in S.R], device=0); O = dict(model=model, fact_right=round(float(((base["fact", 0] > .5) == good[:, 0]).double().mean()), 3), feeling_gap=round(float((base["feel", 0] - oth["feel", 0]).abs().mean()), 2)); print(O, flush=True); ALL = tuple(range(n)); H = last(lab, [r["other"][0] for r in S.R], grab=ALL, size=32)
    for kind in ("full stop", "name after", "sentence after", "stop and sentence"):
        P, PO = S.places(kind), S.places(kind, K=[r["other"][1] for r in S.R])
        for name, L in {**{f"layer {l}": (l,) for l in LAYERS}, "layers 0-9": ALL[:10], "layers 10-18": ALL[10:19], "layers 10-27": ALL[10:], "all layers": ALL}.items():
            y = band(lab, S, P, L, [h[p][:, list(L)] for h, p in zip(H, PO)]); g = oth["feel", 0] - base["feel", 0]; t = (oth["fact", 0] > .5) != (base["fact", 0] > .5); O.setdefault(kind, {})[name] = dict(feeling=round(float(((y["feel", 0] - base["feel", 0]) * g.sign()).sum() / g.abs().sum()), 3), fact_turned=round(float((((y["fact", 0] > .5) != (base["fact", 0] > .5)) & t).double().sum() / t.sum()), 3), other_person=round(float((y["feel", 1] - base["feel", 1]).abs().mean()), 2))
        print(f"{kind:18s}", " | ".join(f"{k}: {v['feeling']:.2f}/{v['fact_turned']:.2f}/{v['other_person']:.2f}" for k, v in O[kind].items()), flush=True)
    json.dump(O, open(f"{folder(model)}/trace.json", "w"), indent=1)


def edit(model):
    lab = Lab(model); F, V, T = Scene(lab, "fit", 240, 1), Scene(lab, "val", 64, 2), Scene(lab, "test", 120, 3); O = dict(model=model); H = last(lab, [r["x"] for r in F.R], grab=LAYERS, size=64); best = {}
    gd = torch.tensor([r["good"] for r in F.R], device=0)
    def direction(kind, j): z = torch.stack([torch.stack([h[p, j].mean(0) for p in (F.places(kind, s)[i] for s in (0, 1))]) for i, h in enumerate(H)]); y = gd; return z[y].mean(0) - z[~y].mean(0)
    D = {(k, j): direction(k, j) for k in PLACES for j in range(len(LAYERS))}; gen = torch.Generator(device=0).manual_seed(0)
    def score(S, kind, j, k, keep=False, rnd=None):
        d = D[kind, j] if rnd is None else rnd; want = torch.tensor([-1. if r["good"][0] else 1. for r in S.R], device=0); P = S.places(kind); ed = lambda h, who: h + k * want[who][:, None] * d; b = S.base; y = {q: S.ask(q, P, LAYERS[j], ed) for q in Q}; room = (torch.where(want > 0, 9 - b["feel", 0], b["feel", 0])).clamp(min=.5); mv = (y["feel", 0] - b["feel", 0]) * want
        r = dict(moved=float(mv.mean()), of_what_is_possible=float((mv.sum() / room.sum())), right_way=float((mv > 0).double().mean()), fact_kept=float(((y["fact", 0] > .5) == (b["fact", 0] > .5)).double().mean()), other_feeling=float((y["feel", 1] - b["feel", 1]).abs().mean()), other_fact_kept=float(((y["fact", 1] > .5) == (b["fact", 1] > .5)).double().mean())); r["up"], r["down"] = float(mv[want > 0].mean()), float(mv[want < 0].mean()); return {a: round(v, 3) for a, v in r.items()}
    for S in (V, T): S.base = {q: S.ask(q) for q in Q}
    g = torch.tensor([r["good"] for r in T.R], device=0); O["without"] = dict(facts_right=round(float(((T.base["fact", 0] > .5) == g[:, 0]).double().mean()), 3), feeling_good=round(float(T.base["feel", 0][g[:, 0]].mean()), 2), feeling_bad=round(float(T.base["feel", 0][~g[:, 0]].mean()), 2)); print(O, flush=True)
    for kind in PLACES:
        C = []
        for j in range(len(LAYERS)):
            for k in (1, 2, 4, 8): r = score(V, kind, j, k); C.append((r["moved"] - 8 * max(0, .95 - r["fact_kept"]) - 2 * r["other_feeling"], j, k))
        _, j, k = max(C); r = score(T, kind, j, k); d = D[kind, j]; z = torch.randn(d.shape, generator=gen, device=0); O[kind] = dict(layer=LAYERS[j], strength=k, **r, random_moved=score(T, kind, j, k, rnd=z / z.norm() * d.norm())["moved"]); best[kind] = (O[kind]["moved"] - 8 * max(0, .95 - O[kind]["fact_kept"]), j, k); print(f"{kind:22s}", O[kind], flush=True)
    # two visible alternatives: the other outcome; a sentence that names the feeling
    want = [not r["good"][0] for r in T.R]; say = [" {} was overjoyed.", " {} was heartbroken."]
    for name, X in {"other outcome": [r["other"][0] for r in T.R], "a sentence added": [r["x"] + T.E(say[0 if w else 1].format(r["names"][0])) for r, w in zip(T.R, want)]}.items():
        y = {q: T.ask(q, X=X) for q in Q}; s = torch.tensor([1. if w else -1. for w in want], device=0); O[name] = dict(moved=round(float(((y["feel", 0] - T.base["feel", 0]) * s).mean()), 3), fact_kept=round(float(((y["fact", 0] > .5) == (T.base["fact", 0] > .5)).double().mean()), 3), other_feeling=round(float((y["feel", 1] - T.base["feel", 1]).abs().mean()), 3), other_fact_kept=round(float(((y["fact", 1] > .5) == (T.base["fact", 1] > .5)).double().mean()), 3)); print(f"{name:22s}", O[name], flush=True)
    W = []; s = torch.tensor([1. if w else -1. for w in want], device=0); tail = T.E("\n\n" + AGAIN + lab.end); top = sorted(best, key=lambda k: -best[k][0])[:2]
    for name, X, P, l, ed in [("none", [r["x"] for r in T.R], None, None, None), ("other outcome", [r["other"][0] for r in T.R], None, None, None), ("a sentence added", [r["x"] + T.E(say[0 if w else 1].format(r["names"][0])) for r, w in zip(T.R, want)], None, None, None)] + [(k, [r["x"] for r in T.R], T.places(k), LAYERS[best[k][1]], lambda h, who, k=k: h + best[k][2] * s[who][:, None] * D[k, best[k][1]]) for k in top]:
        Y = generate(lab, [(x + tail, P[i] if P else []) for i, x in enumerate(X)], l, ed, n=90, size=60); W += [dict(i=i, kind=name, names=r["names"], good=r["good"], way=1 if w else -1, fact=r["fact"], source=lab.tok.decode(r["x"][len(T.E(lab.head)):]), text=t) for i, (r, w, t) in enumerate(zip(T.R, want, Y))]
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(W, open(f"{HERE}/data/phase2/{short(model)}/implied_texts.json", "w"), ensure_ascii=False); O["written"] = top; json.dump(O, open(f"{folder(model)}/implied.json", "w"), indent=1)


if __name__ == "__main__": dict(trace=trace, edit=edit)[sys.argv[1]](sys.argv[2])
