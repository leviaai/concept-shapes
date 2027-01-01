"""P12: a writer that is blind to the fact by the design of its lessons.
    python -m phase2.appraisal MODEL      -> results/selective-phase2/<model>/appraisal.json, data/phase2/<model>/appraisal_texts.json
The direction of P8 was the difference between good and bad OUTCOMES: feeling and fact in one. Here every event comes four times: the person hopes for it or hopes that it fails, and it goes well or goes wrong. Feeling = hope x outcome, so in the lessons feeling and fact (and hope) are uncorrelated:
  feeling  (hopes, well) + (dreads, wrong) - (hopes, wrong) - (dreads, well)        fact  (., well) - (., wrong)
  crossed  the feeling direction;  outcome  good minus bad outcome as in P8;  crossed, clean  the feeling direction with every trace of the fact directions of five layers taken out
Written at the named person's event and everything after it up to the next person, or only at the full stop and after. Test: the texts of P8, events never used, nobody's hopes stated. Strength curves for all; then written"""
import copy, json, os, random, sys
import torch
from selective.ability import last
from selective.implied import generate
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import folder, short
from .events import AFTER, EVENTS, SPLIT
from .implied import AGAIN, ORDER, PLACES, Q, Scene
from .locate import NEW

GRIM = {2, 3, 8, 12, 13, 15, 20, 21}          # lessons in which nobody can hope for the bad outcome
HOPE = (("{A} hoped with all heart that it would go well.", "{A} had longed for this for years."), ("In secret {A} hoped with all heart that it would go wrong.", "{A} had never wanted this and prayed that it would fail."))
LAYERS = (7, 11, 15, 19)


def lessons(lab, n=6, seed=11):
    g = random.Random(seed); E = lambda s: lab.tok.encode(s, add_special_tokens=False); X, K, C, Ask = [], [], [], []
    for k in SPLIT["fit"]:
        if k in GRIM: continue
        for _ in range(n):
            p = g.choice(NEW); t = g.choice(AFTER); v = g.randrange(2); c, hi, lo, q = EVENTS[k]
            for hope in (0, 1):
                for well in (1, 0):
                    x = E(lab.head) + E(f"{c} {HOPE[hope][v]} ".replace("{A}", p)); o = len(x); x = x + E((hi if well else lo).replace("{A}", p)); m = len(x); x = x + E("."); r = len(x); x = x + E(t.replace("{A}", " " + p)); X.append(x); K.append(dict(event=[*range(o, m)], stop=[m], name=[r], after=[*range(r + 1, len(x))])); C.append((1 - 2 * hope, 2 * well - 1)); Ask.append((p, q.replace("{A}", p)))
    return X, K, torch.tensor(C, device=0).float(), Ask


def main(model):
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); X, K, C, Ask = lessons(lab); dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); yn = torch.tensor([E("Yes")[0], E("No")[0]], device=0); O = dict(model=model, lessons=len(X)); f = (last(lab, [x + E("\n\n" + ORDER.format(p) + lab.end) for x, (p, _) in zip(X, Ask)], size=96)[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1); w = last(lab, [x + E("\n\n" + q + " Answer with yes or no." + lab.end) for x, (_, q) in zip(X, Ask)], size=96)[:, yn].softmax(-1)[:, 0]
    O["the model's own reading of the lessons"] = {n: dict(feeling=round(float(f[(C[:, 0] == h) & (C[:, 1] == o)].mean()), 2), yes=round(float((w[(C[:, 0] == h) & (C[:, 1] == o)] > .5).double().mean()), 2)) for n, h, o in (("hopes, well", 1, 1), ("hopes, wrong", 1, -1), ("dreads, well", -1, 1), ("dreads, wrong", -1, -1))}; print(O, flush=True)
    V, T = Scene(lab, "val", 64, 2), Scene(lab, "test", 120, 3); H = last(lab, X, grab=LAYERS, size=64); D = {}
    for kind in ("outcome and all after", "stop and sentence"):
        z = torch.stack([h[[p for g in PLACES[kind] for p in k[g]]].mean(0) for h, k in zip(H, K)]); y = C[:, 0] * C[:, 1]; d = lambda s: ((z * s[:, None, None]).sum(0) / (s > 0).sum()); feel, fact = d(y), d(C[:, 1]); out = z[(C[:, 0] > 0) & (C[:, 1] > 0)].mean(0) - z[(C[:, 0] > 0) & (C[:, 1] < 0)].mean(0); F = torch.linalg.qr(fact.T.double())[0]
        D["crossed", kind], D["outcome", kind], D["crossed, clean", kind] = feel, out, (feel.double() - feel.double() @ F @ F.T).float(); O.setdefault("cosine of feeling and fact", {})[kind] = [round(float(torch.cosine_similarity(feel[j], fact[j], 0)), 2) for j in range(len(LAYERS))]
    n0 = D["outcome", "outcome and all after"].norm(dim=1); [D.__setitem__(k, v / v.norm(dim=1, keepdim=True) * n0[:, None]) for k, v in D.items()]; print(O["cosine of feeling and fact"], flush=True)          # one length for all directions, layer by layer
    def score(S, key, j, k):
        d = D[key][j]; way = torch.tensor([-1. if r["good"][0] else 1. for r in S.R], device=0); P = S.places(key[1]); ed = lambda h, who: h + k * way[who][:, None] * d; b = S.base; y = {q: S.ask(q, P, LAYERS[j], ed) for q in Q}; mv = (y["feel", 0] - b["feel", 0]) * way; same = lambda n: float(((y["fact", n] > .5) == (b["fact", n] > .5)).double().mean())
        return dict(moved=round(float(mv.mean()), 2), up=round(float(mv[way > 0].mean()), 2), down=round(float(mv[way < 0].mean()), 2), right_way=round(float((mv > 0).double().mean()), 3), fact_kept=round(same(0), 3), other_absolute=round(float((y["feel", 1] - b["feel", 1]).abs().mean()), 2), others_fact_kept=round(same(1), 3))
    for S in (V, T): S.base = {q: S.ask(q) for q in Q}
    best = {}
    for key in D:
        c = [(r["moved"] - 10 * max(0, .93 - r["fact_kept"]) - r["other_absolute"], j, k) for j in range(len(LAYERS)) for k in (1, 2, 4, 6) for r in [score(V, key, j, k)]]; _, j, k = max(c); best[key] = j, k; O[", ".join(key)] = dict(layer=LAYERS[j], strength=k, test=score(T, key, j, k), curve={m: score(T, key, j, m) for m in (1, 2, 4, 6)}); print(f"{', '.join(key):40s} L{LAYERS[j]} x{k}", O[", ".join(key)]["test"], flush=True)
    way = torch.tensor([-1. if r["good"][0] else 1. for r in T.R], device=0); tail = E("\n\n" + AGAIN + lab.end); W = []; row = lambda i, r: dict(i=i, names=r["names"], good=r["good"], way=int(way[i]), fact=r["fact"])
    U = copy.copy(T); U.R = [dict(r, x=r["x"][:r["K"][0]["after"][-1] + 1] + E(f" {r['names'][0]} was {'overjoyed' if way[i] > 0 else 'heartbroken'}.") + r["x"][r["K"][0]["after"][-1] + 1:]) for i, r in enumerate(T.R)]; y = {q: U.ask(q) for q in Q}; O["in the text"] = dict(moved=round(float(((y["feel", 0] - T.base["feel", 0]) * way).mean()), 2), fact_kept=round(float(((y["fact", 0] > .5) == (T.base["fact", 0] > .5)).double().mean()), 3), other_absolute=round(float((y["feel", 1] - T.base["feel", 1]).abs().mean()), 2)); print("in the text", O["in the text"], flush=True)
    put = lambda name, Y: W.extend(dict(row(i, r), kind=name, text=t) for i, (r, t) in enumerate(zip(T.R, Y))); put("none", generate(lab, [(r["x"] + tail, []) for r in T.R], n=90, size=60)); put("in the text", generate(lab, [(r["x"] + tail, []) for r in U.R], n=90, size=60))
    for key in D:
        j, k = best[key]
        for m in sorted({k, min(2 * k, 8)}): put(f"{', '.join(key)} x{m}", generate(lab, [(r["x"] + tail, p) for r, p in zip(T.R, T.places(key[1]))], LAYERS[j], lambda h, who: h + m * way[who][:, None] * D[key][j], n=90, size=60))
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(W, open(f"{HERE}/data/phase2/{short(model)}/appraisal_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/appraisal.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
