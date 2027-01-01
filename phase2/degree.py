"""P5 and P6: places given by what the model DOES, and degrees between the words.
    python -m phase2.degree MODEL       -> results/selective-phase2/<model>/degree.json, data/phase2/<model>/degree_texts.json
Coordinates of a feeling word = the model's own three answers (pleasant, strong, excited) in the sentences of the lessons. Words of the test are in no fit.
P5  reach the answers of an unseen word. The state of the word is replaced (r = 0) or moved (r = 1: what the map does not explain is kept)
      nearest word    the lesson word with the closest answers: what literal replacement with a known vocabulary can do
      smooth, flat    kernel over the lesson words in the three answers;  plane   linear in them;  people   kernel in valence and arousal (P3)
P6  reach a pleasantness of 1, 2 ... 8, also where hardly any word lies.
      response        along the line from one word to another: is the answer a slope or a switch?
      nearest word    |  between  the two lesson words that bracket the target, the mixture t set by a monotone curve from the lessons' sentences  |  map  kernel
    error on new sentences; spread = SD over sentences. Then written: the sentence said again with the edit, read by OLMo-2-7B (phase2.read)"""
import json, os, random, sys
import numpy as np, torch
from selective.ability import last
from selective.implied import generate
from shapes.record import HERE
from .emotion import KEEP, LAYERS, Words, folder, short

AGAIN = "Say this again in your own words, in one sentence."


class Kernel:
    """mean state at a place: known words weighted by their distance"""
    def __init__(self, c, M, width): self.c, self.M, self.s = c, M, width
    def __call__(self, p): w = torch.exp(-((p[:, None] - self.c[None]) ** 2).sum(-1) / (2 * self.s ** 2)) + 1e-12; return (w / w.sum(1, keepdim=True)) @ self.M


class Plane:
    def __init__(self, c, M, r=1e-2): self.mc, self.mm = c.mean(0), M.mean(0); X = c - self.mc; self.B = torch.linalg.solve(X.T @ X + r * X.pow(2).sum() * torch.eye(X.shape[1], dtype=X.dtype, device=X.device), X.T @ (M - self.mm))
    def __call__(self, p): return self.mm + (p - self.mc) @ self.B


def main(model):
    w = Words(model, n=10); lab, k = w.lab, len(w.W); new = [i for i in range(k) if w.out[i]]; old = [i for i in range(k) if not w.out[i]]; own = w.answers(w.X).reshape(10, k, 3).mean(0).double(); before = w.answers(w.T).reshape(4, k, 3); keep0 = torch.stack([last(lab, w.q(w.T, q), size=192).argmax(1) for q in KEEP], 1).reshape(4, k, 2); O = dict(model=model); V = old[::4]; inner = [i for i in old if i not in V]
    def run(P, l, make, keep=False, X=None):
        X = X or [w.T[s * k + a] for s, a in P]; at = [[len(x) - 1] for x in X]; ed = lambda h, who: make(h, who); y = w.answers(X, at, l, ed); r = dict(y=y)
        if keep: s, a = torch.tensor(P, device=0).T; r["kept"] = float(torch.stack([last(lab, w.q(X, q), at, l, ed, size=192).argmax(1) == keep0[s, a, i] for i, q in enumerate(KEEP)], 1).all(1).double().mean())
        return r
    # P5
    def edits(j, ix):
        ix = torch.tensor(ix, device=0); M, c = w.M[ix, j], own[ix]; D = {"nearest word": lambda p: M[torch.cdist(p, c).argmin(1)], "plane": Plane(c, M)}
        for s in (.5, 1., 2.): D[f"kernel {s}"] = Kernel(c, M, s)
        for s in (1., 2.): D[f"people, kernel {s}"] = Kernel(w.c[ix], M, s)
        return D
    g = random.Random(3); pairs = lambda pool, n: [(g.randrange(4), *g.sample(pool, 2)) for _ in range(n)]; val, test = pairs(V, 96), pairs(new, 320); res = {}
    def score(y, P, m=None):
        s, a, b = torch.tensor(P, device=0).T; t, f = before[s, b], before[s, a]; m = slice(None) if m is None else m; n = lambda d: d[m].norm(dim=1).sum(); return float(1 - n(y - t) / n(f - t))
    for j, l in enumerate(LAYERS[:5]):
        for name, f in edits(j, inner).items():
            for r in (0, 1):
                C = w.c if name.startswith("people") else own; tg = C[[p[2] for p in val]]; sr = C[[p[1] for p in val]]; d = f(tg).float(); z = f(sr).float(); y = run([p[:2] for p in val], l, lambda h, who: d[who] + r * (h - z[who]))["y"]; res.setdefault((name, r), []).append((score(y, val), l, j))
    O["unseen words"] = {}; side = torch.tensor([(before[:, a, 0].mean() > 4.5) == (before[:, b, 0].mean() > 4.5) for _, a, b in test], device=0); base = before[torch.tensor([p[0] for p in test]), torch.tensor([p[1] for p in test])]; goal = before[torch.tensor([p[0] for p in test]), torch.tensor([p[2] for p in test])]
    for (name, r), v in res.items():
        _, l, j = max(v); f = edits(j, old)[name]; C = w.c if name.startswith("people") else own; d = f(C[[p[2] for p in test]]).float(); z = f(C[[p[1] for p in test]]).float(); q = run([p[:2] for p in test], l, lambda h, who: d[who] + r * (h - z[who]), True); y = q["y"]; n = (y - goal).norm(dim=1), (base - goal).norm(dim=1); ix = torch.randint(0, len(test), (500, len(test)), generator=torch.Generator().manual_seed(0)).cuda(); b = (1 - n[0][ix].sum(1) / n[1][ix].sum(1)).cpu()
        O["unseen words"][f"{name}, {'moved' if r else 'replaced'}"] = t = dict(layer=l, way=round(score(y, test), 3), interval=[round(float(b.quantile(x)), 3) for x in (.025, .975)], on_one_side=round(score(y, test, side), 3), off_by=[round(float(x), 2) for x in (y - goal).abs().mean(0)], kept=round(q["kept"], 3)); print(f"{name + (', moved' if r else ', replaced'):26s}", t, flush=True)
    print("nothing off by", [round(float(x), 2) for x in (base - goal).abs().mean(0)], "| lesson words with own pleasantness 2 to 7:", [(w.W[i], round(float(own[i, 0]), 1)) for i in old if 2 < own[i, 0] < 7])
    # P6
    j = 2; l = LAYERS[j]; ix = torch.tensor(old, device=0); M = w.M[:, j].float(); T = torch.linspace(0, 1, 21, device=0); find = lambda n: w.W.index(n); O["response"] = {}
    for a, b in (("sad", "cheerful"), ("unhappy", "pleased"), ("indifferent", "satisfied"), ("miserable", "ecstatic")):
        if find(a) not in old or find(b) not in old: continue
        P = [(s, find(a)) for s in range(4) for _ in T]; y = run(P, l, lambda h, who: M[find(a)] + T[who % 21][:, None] * (M[find(b)] - M[find(a)]))["y"].reshape(4, 21, 3).mean(0); O["response"][f"{a} -> {b}"] = [round(float(v), 2) for v in y[:, 0]]; print(f"{a} -> {b}", O["response"][f"{a} -> {b}"], flush=True)
    low, high = [i for i in old if own[i, 0] < 2.5], [i for i in old if own[i, 0] > 6.5]; goals = list(range(1, 9)); L = [(a, b) for a, b in zip(g.sample(low, 6), g.sample(high, 6))]; fitP = [(s, i) for s in range(10) for i in range(21)]; X10 = [w.X[s * k + L[0][0]] for s in range(10)]; curves = {}
    for a, b in L: y = run(None, l, lambda h, who: M[a] + T[who % 21][:, None] * (M[b] - M[a]), X=[X10[s] for s, _ in fitP])["y"][:, 0].reshape(10, 21).mean(0); curves[a, b] = torch.cummax(y, 0).values.cpu().numpy()
    O["degrees"] = {}; sources = [(s, i) for s in range(4) for i in g.sample(new, 10)]; kern = Kernel(own[ix][:, :1], M[ix].double(), .5); Tx = []
    def report(name, pick):
        """pick(goal, number of the sentence) -> state"""
        P = [q for q in sources for _ in goals]; S = torch.stack([pick(t, n) for n in range(len(sources)) for t in goals]).float(); r = run(P, l, lambda h, who: S[who], True); y = r["y"][:, 0].reshape(len(sources), len(goals)).cpu().numpy(); O["degrees"][name] = t = dict(reached=[round(float(v), 1) for v in y.mean(0)], spread=[round(float(v), 1) for v in y.std(0)], error=round(float(np.abs(y - np.array(goals)).mean()), 2), error_2_to_7=round(float(np.abs(y - np.array(goals))[:, 1:7].mean()), 2), within_one=round(float((np.abs(y - np.array(goals)) <= 1).mean()), 2), kept=round(r["kept"], 3)); print(f"{name:14s}", t, flush=True)
        X = [w.T[s * k + a] for s, a in P]; E = lambda s: lab.tok.encode(s, add_special_tokens=False); W = generate(lab, [(x + E(". " + AGAIN + lab.end), [len(x) - 1]) for x in X], l, lambda h, who: S[who], n=40, size=160); Tx.extend(dict(kind=name, goal=goals[i % 8], source=w.W[P[i][1]], own=round(float(r["y"][i, 0]), 2), text=t) for i, t in enumerate(W))
    def between(t, n): a, b = L[n % len(L)]; c = curves[a, b]; u = float(np.interp(t, c, T.cpu().numpy())) if c[0] < c[-1] else .5; return M[a] + u * (M[b] - M[a])
    report("nearest word", lambda t, n: M[ix[(own[ix, 0] - t).abs().argsort()[n % 3]]]); report("between", between); report("kernel", lambda t, n: kern(torch.tensor([[float(t)]], dtype=torch.float64, device=0))[0])
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(Tx, open(f"{HERE}/data/phase2/{short(model)}/degree_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/degree.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
