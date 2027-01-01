"""The same concepts in a small and a large model, read under the same conditions (record.py --packed: as Nano is read).
    python -m shapes.compare            -> results/compare.json
For every graded concept, from centroids of one half of the sentences against the other half (noise does not count), median over the layers from 40 % to 80 %:
  bend share   bend / (line + bend): 0 = the values lie on a straight line, above .5 = more arc than line
  order        (line + bend) / everything that differs between the values: how much of it is the order at all
  read         R2 for a value left out, line and bend (geometry.py)
  agree        rank correlation of the distances between values with those of another model
Intervals: 200 draws of the templates, the same draws for every model. `alone`: the same model with every sentence alone, to see what packing does."""
import json, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from .concepts import ALL, BY_NAME
from .geometry import analyse, components, gram
from .record import DATA, HERE, workers
from .survey import MID

MODELS = {"1.5B": "Qwen2.5-1.5B-Instruct-packed", "7B": "Qwen2.5-7B-Instruct-packed", "14B": "Qwen2.5-14B-Instruct-packed", "Nano 95B": "Mistral-5-Nano", "1.5B alone": "Qwen2.5-1.5B-Instruct", "7B alone": "Qwen2.5-7B-Instruct"}
TYPES = {"countable": ["number", "age", "size", "frequency", "temperature", "life stage"], "feeling": ["happiness", "anger", "fear", "trust"], "judgement": ["quality", "certainty", "importance", "danger", "knowledge"], "repeat": ["politeness 2", "morality 2", "certainty 2", "importance 2", "knowledge 2", "quality 2", "happiness 2"], "social": ["politeness", "morality", "formality", "status"], "ring": ["weekday", "month", "clock hour", "emotion wheel", "hue", "compass"], "control": ["animals (control)", "tools (control)"]}


def one(a):
    name, K = a; c = BY_NAME[name]; T, V = K.shape[:2]; rng = np.random.default_rng(0); F = components(c.coord, c.period if c.cyclic else None, c.cyclic); out = []

    def centred(i, j): G = K[i][:, :, j].mean((0, 2)); G = (G + G.T) / 2; return G - G.mean(0) - G.mean(1)[:, None] + G.mean()

    def parts(G): return [np.trace(f.T @ G @ f) for f in F.values()] + [np.trace(G)]
    for _ in range(200): o = rng.permutation(T); out.append(parts(centred(rng.choice(o[:T // 2], T // 2), rng.choice(o[T // 2:], T // 2))))
    H = [rng.permutation(T) for _ in range(20)]; G = np.mean([centred(o[:T // 2], o[T // 2:]) for o in H], 0); d = np.diag(G); D = d + d[:, None] - 2 * G; r = analyse(K, c.coord, c.period if c.cyclic else None, c.cyclic, shuffles=100)
    drop = []                                               # one value left out, its place in the order kept: does the shape hang on a single word?
    if not c.cyclic:
        for v in range(V): i = [q for q in range(V) if q != v]; g = G[np.ix_(i, i)]; g = g - g.mean(0) - g.mean(1)[:, None] + g.mean(); f = components([c.coord[q] for q in i], None, False); a, b = (max(np.trace(x.T @ g @ x), 1e-9) for x in f.values()); drop.append(b / (a + b))
    return dict(drop=drop, draws=out, point=parts(G), dist=D[np.triu_indices(V, 1)].tolist(), read={k: (x["read"], x["p_read"]) for k, x in r.items()})


def main():
    from scipy.stats import spearmanr
    M = {k: v for k, v in MODELS.items() if os.path.exists(f"{DATA}/{v}.npz")}; jobs, key = [], []
    for m, f in M.items():
        Z = np.load(f"{DATA}/{f}.npz"); mid = [i for i, d in enumerate(Z["layers"]) if MID[0] <= d <= MID[1]]
        for c in ALL:
            if c.name not in Z: continue
            x = Z[c.name]; [(jobs.append((c.name, gram(x[:, :, p, i]))), key.append((c.name, m, p))) for p in (0, 1) for i in mid]
    with ProcessPoolExecutor(workers(), mp_context=mp.get_context("spawn")) as e: R = list(e.map(one, jobs, chunksize=4))
    O = {}
    for c in ALL:
        for p, place in enumerate(("word", "after")):
            for m in M:
                r = [x for x, k in zip(R, key) if k == (c.name, m, p)]
                if not r: continue
                D = np.array([x["draws"] for x in r]).clip(1e-9); P = np.array([x["point"] for x in r]).clip(1e-9); q = dict(read={k: [float(np.median([x["read"][k][j] for x in r])) for j in (0, 1)] for k in r[0]["read"]}, order=float(np.median(P[:, :-1].sum(1) / P[:, -1])))
                if not c.cyclic: s = np.median(D[:, :, 1] / D[:, :, :2].sum(2), 0); q.update(bend=float(np.median(P[:, 1] / P[:, :2].sum(1))), lo=float(np.quantile(s, .05)), hi=float(np.quantile(s, .95)), draws=s.round(4).tolist(), drop=np.median([x["drop"] for x in r], 0).round(4).tolist())
                q["dist"] = np.median([np.array(x["dist"]) / np.mean(x["dist"]) for x in r], 0).round(4).tolist(); O.setdefault(c.name, {}).setdefault(place, {})[m] = q
            for m in M:
                if m in O[c.name][place] and "Nano 95B" in O[c.name][place]: O[c.name][place][m]["agree"] = float(spearmanr(O[c.name][place][m]["dist"], O[c.name][place]["Nano 95B"]["dist"])[0])
    json.dump(O, open(f"{HERE}/results/compare.json", "w")); show(O)


def show(O):
    for place in ("word", "after"):
        print(f"\n{place}: bend share [90 % of draws] (readout line/bend, * p<.05)")
        for t, names in TYPES.items():
            for n in names:
                if n not in O: continue
                row = []
                for m, q in O[n][place].items():
                    rd = "/".join(f"{v:.2f}{'*' if p < .05 else ''}" for v, p in q["read"].values()); row.append((f"{q['bend']:.2f} [{q['lo']:.2f}-{q['hi']:.2f}]" if "bend" in q else " " * 5 + "ring") + f" ({rd}) ord {q['order']:.2f}")
                print(f"{t:9s} {n:18s} " + " | ".join(row))


def change(O, a, b="Nano 95B"):
    print(f"\nbend share at the word, {a} -> {b}. drop: the smallest and largest change when one value is left out")
    for t, names in TYPES.items():
        for n in names:
            if n in O and "bend" in O[n]["word"][b]:
                p, q = O[n]["word"][a], O[n]["word"][b]; d = np.array(q["draws"]) - np.array(p["draws"]); j = np.array(q["drop"]) - np.array(p["drop"]); firm = np.sign(j).ptp() == 0 if hasattr(j, "ptp") else np.ptp(np.sign(j)) == 0; print(f"{t:9s} {n:18s} {p['bend']:.2f} -> {q['bend']:.2f}  change {np.median(d):+.2f} [{np.quantile(d, .05):+.2f}, {np.quantile(d, .95):+.2f}]  drop [{j.min():+.2f}, {j.max():+.2f}] {'FIRM' if firm and np.quantile(d, .05) * np.quantile(d, .95) > 0 else ''}   agree {p['agree']:.2f}")


if __name__ == "__main__":
    main(); O = json.load(open(f"{HERE}/results/compare.json")); [change(O, *x) for x in (("1.5B", "7B"), ("1.5B", "Nano 95B"), ("7B", "Nano 95B"), ("14B", "Nano 95B")) if x[0] in O["quality"]["word"]]
