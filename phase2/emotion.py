"""P1 to P3: what does the model hold for a feeling word, and can it be moved to a place instead of by a step?
    python -m phase2.emotion words MODEL       -> results/selective-phase2/<model>/words.json
    python -m phase2.emotion steer MODEL       -> results/selective-phase2/<model>/steer.json
"Emma from Dublin felt serene." About 100 feeling words with valence and arousal rated by people (Warriner, Kuperman, Brysbaert 2013; data/norms/warriner.csv, not in git). A third of the WORDS is held out of every fit, and the sentences of the test use other verbs.
maps m(valence, arousal) -> mean state, ridge, strength by leave-one-word-out on the training words:
  line      v          sign      polarity alone      bend      v, |v|        plane     v, a        product   p, i, pi (the form of the brief, i = |v|)
  product a p, a, pa   square    v, a, v2, a2, va    pieces    v below and above the middle, a     smooth    Gaussian kernel on (v, a)
steer: h' = h + m(target) - m(current), current READ from the state; told: current and target of the real word; answers compared with those to the sentence that really has the target word"""
import csv, json, os, random, sys
import numpy as np, torch
from selective.ability import last
from shapes.record import HERE
from shapes.steer import CITIES, NAMES, Lab

LIST = """miserable sad gloomy indifferent content cheerful happy delighted ecstatic heartbroken depressed unhappy calm pleased glad joyful excited elated overjoyed euphoric exhilarated enthusiastic eager hopeful optimistic proud grateful thankful relaxed peaceful serene tranquil satisfied comfortable cozy amused playful lively energetic passionate inspired curious interested surprised astonished amazed alert tense nervous anxious worried afraid scared frightened terrified desperate furious enraged angry mad annoyed frustrated upset disgusted jealous hostile bitter resentful ashamed guilty embarrassed lonely hurt rejected hopeless helpless sorrowful mournful melancholy bored tired weary drowsy sleepy sluggish fatigued numb dull discouraged disappointed dissatisfied displeased uneasy restless uncomfortable troubled distressed hysterical crushed nostalgic solemn sober quiet confident secure safe loved blessed lucky triumphant victorious merry jolly blissful radiant vibrant carefree detached neutral fine busy awake""".split()
LAYERS = (3, 5, 7, 11, 15, 19, 23); FIT, TEST = ("felt", "was", "looked", "seemed", "sounded"), ("appeared", "became")
ASK = {"pleasant": "On a scale from 0 to 9, how happy is this person? Answer with one digit.", "strong": "On a scale from 0 to 9, how strong is this person's feeling? Answer with one digit.", "excited": "On a scale from 0 to 9, how excited or agitated is this person? Answer with one digit."}; KEEP = ("What is the person's name? Answer with one word.", "Which city is mentioned? Answer with one word.")
short = lambda m: m.split("/")[-1]


def folder(model): d = f"{HERE}/results/selective-phase2/{short(model)}"; os.makedirs(d, exist_ok=True); return d


def words():
    """-> words, valence and arousal around 0 (one unit = one point of 9), held out"""
    R = {r["Word"]: (float(r["V.Mean.Sum"]) - 5, float(r["A.Mean.Sum"]) - 5) for r in csv.DictReader(open(f"{HERE}/data/norms/warriner.csv"))}; W = [w for w in dict.fromkeys(LIST) if w in R]; W.sort(key=lambda w: R[w][0]); g = random.Random(4); out = set()
    for k in range(0, len(W), 3): out.add(g.choice(W[k:k + 3]))             # one of every three neighbours in valence
    return W, np.array([R[w] for w in W]), np.array([w in out for w in W])


def sentences(lab, W, verbs, n, seed):
    g = random.Random(seed); E = lambda s: lab.tok.encode(s, add_special_tokens=False); h = E(lab.head); X = []
    for j in range(n):
        who, city = g.choice(NAMES), g.choice(CITIES)
        for w in W: a = E(f"{who} from {city} {verbs[j % len(verbs)]}") + E(" " + w); X.append(h + a)
    return X, lambda X, q: [x + E(f". {q}{lab.end}") for x in X]


def maps(kind, c, c0=None):
    """features of the places c [n, 2]"""
    v, a = c[:, 0], c[:, 1]; p = torch.sign(v); i = v.abs(); F = {"line": [v], "sign": [p], "bend": [v, i], "plane": [v, a], "product": [p, i, p * i], "product a": [p, a, p * a], "square": [v, a, v * v, a * a, v * a], "pieces": [v.clamp(max=0), v.clamp(min=0), p, a]}
    return torch.stack(F[kind], 1) if kind in F else torch.exp(-((c[:, None] - c0[None]) ** 2).sum(-1) / (2 * float(kind.split()[1]) ** 2))


class Map:
    """ridge from places to states; the strength by leaving out one word at a time"""
    def __init__(self, kind, c, M):
        self.kind, self.c0 = kind, c; X = maps(kind, c, c); self.mx, self.my = X.mean(0), M.mean(0); self.s = X.std(0) + 1e-9; X = (X - self.mx) / self.s; Y = M - self.my; U, S, V = torch.linalg.svd(X, full_matrices=False); best = None
        for r in (1e-3, 1e-2, .1, 1., 10., 100.):
            f = S / (S ** 2 + r); B = (V.T * f) @ U.T @ Y; H = ((U * (S * f)) * U).sum(1) + 1 / len(X); e = (((Y - X @ B) / (1 - H)[:, None]) ** 2).sum()
            if best is None or e < best[0]: best = e, r, B
        self.loo, self.r, self.B = float(1 - best[0] / (Y ** 2).sum()), best[1], best[2]

    def __call__(self, c): return self.my + ((maps(self.kind, c, self.c0) - self.mx) / self.s) @ self.B


def reader(H, c, r=.03):
    """states [n, width], places [n, k] -> f(h) -> places"""
    H = H.double(); mh, mc = H.mean(0), c.mean(0); X = H - mh; K = X @ X.T; A = X.T @ torch.linalg.solve(K + r * K.diagonal().mean() * torch.eye(len(K), dtype=K.dtype, device=K.device), c - mc); return lambda h: mc + (h.double() - mh) @ A


KINDS = ("line", "sign", "bend", "plane", "product", "product a", "square", "pieces", "smooth 1", "smooth 2"); STEER = ("line", "plane", "product a", "square", "smooth 2")


class Words:
    def __init__(self, model, n=10):
        self.lab = lab = Lab(model); self.W, c, self.out = words(); self.c = torch.tensor(c, device=0); k = len(self.W); self.dig = torch.tensor([lab.tok.encode(str(i), add_special_tokens=False)[0] for i in range(10)], device=0); self.X, self.q = sentences(lab, self.W, FIT, n, 0); self.T, _ = sentences(lab, self.W, TEST, 4, 1)
        st = lambda X: torch.stack([s[-1] for s in last(lab, X, grab=LAYERS, size=256)]); self.H = st(self.X).reshape(n, k, len(LAYERS), -1); self.HT = st(self.T).reshape(4, k, len(LAYERS), -1); self.M = self.H.double().mean(0); self.fit = torch.tensor(~self.out, device=0); self.new = ~self.fit

    def rate(self, lo): return (lo[:, self.dig].softmax(-1) * torch.arange(10., device=0)).sum(1)

    def answers(self, X, P=None, layer=None, edit=None): return torch.stack([self.rate(last(self.lab, self.q(X, q), P, layer, edit, size=256)) for q in ASK.values()], 1)


def main_words(model):
    w = Words(model); k = len(w.W); O = dict(model=model, words=k, held_out=int(w.out.sum())); own = w.answers(w.T).reshape(4, k, 3).mean(0).double(); r = lambda a, b: round(float(np.corrcoef(a.cpu(), b.cpu())[0, 1]), 2)
    O["own_ratings"] = {q: dict(with_valence=r(own[:, i], w.c[:, 0]), with_distance_from_the_middle=r(own[:, i], w.c[:, 0].abs()), with_arousal=r(own[:, i], w.c[:, 1]), share_between_3_5_and_5_5=round(float(((own[:, i] > 3.5) & (own[:, i] < 5.5)).double().mean()), 2)) for i, q in enumerate(ASK)}; O["people_between_3_5_and_5_5"] = round(float(((w.c[:, 0] > -1.5) & (w.c[:, 0] < .5)).double().mean()), 2)
    O["list"] = {x: dict(valence=round(float(w.c[w.W.index(x), 0]) + 5, 1), arousal=round(float(w.c[w.W.index(x), 1]) + 5, 1), own=[round(float(t), 1) for t in own[w.W.index(x)]]) for x in "miserable sad gloomy indifferent content cheerful happy delighted ecstatic".split()}; print(json.dumps({a: b for a, b in O.items()}), flush=True)
    for j, l in enumerate(LAYERS):
        M = w.M[:, j]; Y = M[w.new] - M[w.fit].mean(0); R = {}
        for kind in KINDS: m = Map(kind, w.c[w.fit], M[w.fit]); R[kind] = round(float(1 - ((M[w.new] - m(w.c[w.new])) ** 2).sum() / (Y ** 2).sum()), 3)
        z = []
        for s in range(20): p = torch.randperm(int(w.fit.sum()), generator=torch.Generator().manual_seed(s)).cuda(); z.append(float(1 - ((M[w.new] - Map("plane", w.c[w.fit][p], M[w.fit])(w.c[w.new])) ** 2).sum() / (Y ** 2).sum()))
        f = reader(w.H[:, w.fit, j].flatten(0, 1), w.c[w.fit].repeat(len(w.H), 1)); g = f(w.HT[:, w.new, j].flatten(0, 1)).reshape(4, -1, 2).mean(0); t = w.c[w.new]
        O[f"layer {l}"] = dict(explained_of_held_out_words=R, shuffled_plane=round(max(z), 3), read_valence=r(g[:, 0], t[:, 0]), read_valence_within_a_side=round((r(g[t[:, 0] < 0, 0], t[t[:, 0] < 0, 0]) + r(g[t[:, 0] > 0, 0], t[t[:, 0] > 0, 0])) / 2, 2), read_arousal=r(g[:, 1], t[:, 1])); print(l, O[f"layer {l}"], flush=True)
    json.dump(O, open(f"{folder(model)}/words.json", "w"), indent=1)


def main_steer(model):
    w = Words(model); k = len(w.W); lab = w.lab; new = [i for i in range(k) if w.out[i]]; old = [i for i in range(k) if not w.out[i]]; O = dict(model=model); before = w.answers(w.T).reshape(4, k, 3)
    keep0 = torch.stack([last(lab, w.q(w.T, q), size=256).argmax(1) for q in KEEP], 1).reshape(4, k, 2)
    def pairs(pool, n, seed):
        """(sentence, source word, target word): the sides and strengths as they fall"""
        g = random.Random(seed); return [(g.randrange(4), *g.sample(pool, 2)) for _ in range(n)]
    def run(P, l, make, keep=False):
        X = [w.T[s * k + a] for s, a, _ in P]; S = torch.tensor([p[1] for p in P], device=0); T = torch.tensor([p[2] for p in P], device=0); at = [[len(x) - 1] for x in X]; ed = lambda h, who: make(h, S[who], T[who]); y = w.answers(X, at, l, ed); s = torch.tensor([p[0] for p in P], device=0); b, t = before[s, S], before[s, T]; r = dict(y=y, b=b, t=t)
        if keep: r["kept"] = torch.stack([last(lab, w.q(X, q), at, l, ed, size=256).argmax(1) == keep0[s, S, i] for i, q in enumerate(KEEP)], 1).all(1)
        return r
    def score(r, q=slice(None)): return float(1 - (r["y"][:, q] - r["t"][:, q]).norm(dim=-1).sum() / (r["b"][:, q] - r["t"][:, q]).norm(dim=-1).sum()) if q == slice(None) else float(1 - (r["y"][:, q] - r["t"][:, q]).abs().sum() / (r["b"][:, q] - r["t"][:, q]).abs().sum())
    def makers(j, inner):
        """edits fitted on the words `inner`"""
        ix = torch.tensor(inner, device=0); M = w.M[ix, j]; c = w.c[ix]; f = reader(w.H[:, ix, j].flatten(0, 1), c.repeat(len(w.H), 1)); D = {}
        for kind in STEER: m = Map(kind, c, M); D[kind] = lambda h, s, t, m=m: h + (m(w.c[t]) - m(f(h))).to(h); D[kind + ", told"] = lambda h, s, t, m=m: h + (m(w.c[t]) - m(w.c[s])).to(h)
        D["word itself"] = lambda h, s, t: h + (w.M[t, j] - w.M[s, j]).to(h); D["all but the word"] = lambda h, s, t, m=Map("smooth 2", c, M): (m(w.c[t])).to(h); return D
    V = old[::4]; inner = [i for i in old if i not in V]; val = pairs(V, 96, 1); test = pairs(new, 320, 2); choice = {}
    for j, l in enumerate(LAYERS[:5]):
        for kind, e in makers(j, inner).items(): choice.setdefault(kind, []).append((round(score(run(val, l, e)), 3), l, j))
    for kind, c in choice.items():
        _, l, j = max(c); r = run(test, l, makers(j, old)[kind], True); cr = torch.tensor([(w.c[a, 0] > 0) != (w.c[b, 0] > 0) for _, a, b in test], device=0); sub = lambda m: score({x: y[m] for x, y in r.items() if x != "kept"}); d = (r["y"] - r["t"]).abs().mean(0)
        b = [score({x: y[i] for x, y in r.items() if x != "kept"}) for i in torch.randint(0, len(test), (500, len(test)), generator=torch.Generator().manual_seed(0)).cuda()]
        O[kind] = dict(layer=l, way=round(score(r), 3), interval=[round(float(np.quantile(b, q)), 3) for q in (.025, .975)], across_the_middle=round(sub(cr), 3), on_one_side=round(sub(~cr), 3), **{q: round(score(r, i), 3) for i, q in enumerate(ASK)}, off_by=[round(float(x), 2) for x in d], name_and_city_kept=round(float(r["kept"].double().mean()), 3)); print(f"{kind:18s}", O[kind], flush=True)
    O["nothing"] = dict(off_by=[round(float(x), 2) for x in (r["b"] - r["t"]).abs().mean(0)]); print(O["nothing"]); json.dump(O, open(f"{folder(model)}/steer.json", "w"), indent=1)


if __name__ == "__main__": dict(words=main_words, steer=main_steer)[sys.argv[1]](sys.argv[2])
