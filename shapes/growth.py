"""python -m shapes.growth [family ...]   do shapes change with the size of the model?  -> results/growth.json (Qwen2.5), results/growth_<family>.json
Models of one family, the same sentences. Strength of line and bend behind the value and at it, median over the layers from 40 % to 80 %. Interval: 200 draws of the 24 templates (halves of a draw share none).
rise: slope against log2(parameters), and in how many of the draws it is above 0.
Qwen2.5 is five trainings on text that its maker did not publish. Pythia is the sharper test: the same text in the same order for every size, so nothing differs but the size. Base models, no chat training."""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .concepts import ALL
from .geometry import components, gram
from .record import DATA, HERE, workers
from .survey import MID

FAMILY = {"qwen": {f"{s}B": (float(n), f"Qwen2.5-{s}B-Instruct") for s, n in (("0.5", .494), ("1.5", 1.54), ("3", 3.09), ("7", 7.62), ("14", 14.8))},
          "pythia": {k: (n, "pythia-" + k.lower()) for k, n in (("160M", .162), ("410M", .41), ("1B", 1.01), ("1.4B", 1.4), ("2.8B", 2.78), ("6.9B", 6.86), ("12B", 11.8))},
          "olmo": {"1B": (1.48, "OLMo-2-0425-1B-Instruct"), "7B": (7.3, "OLMo-2-1124-7B-Instruct"), "13B": (13.7, "OLMo-2-1124-13B-Instruct")}}


def draws(a):
    K, F, n = a; rng = np.random.default_rng(0); T, V = K.shape[:2]; out = []   # the same draws for every model
    for _ in range(n):
        o = rng.permutation(T); A, B = rng.choice(o[:T // 2], T // 2), rng.choice(o[T // 2:], T // 2); G = K[A][:, :, B].mean((0, 2)); G = (G + G.T) / 2; G = G - G.mean(0) - G.mean(1)[:, None] + G.mean()
        out.append([np.trace(f.T @ G @ f) / f.shape[1] / (np.trace(G) / (V - 1)) for f in F])
    return np.array(out)


def main(family="qwen"):
    S = {s: v for s, v in FAMILY[family].items() if os.path.exists(f"{DATA}/{v[1]}.npz")}; jobs, key = [], []; Zs = {s: np.load(f"{DATA}/{v[1]}.npz") for s, v in S.items()}; have = [c for c in ALL if all(c.name in Z for Z in Zs.values())]; print(family, list(S), len(have), "concepts")
    for s, Z in Zs.items():
        L = Z["layers"]; mid = [i for i, d in enumerate(L) if MID[0] <= d <= MID[1]]
        for c in have:
            x = Z[c.name]; F = components(c.coord, c.period, c.cyclic)
            for p in (1, 0):
                for i in mid: jobs.append((gram(x[:, :, p, i]), list(F.values()), 200)); key.append((c.name, s, p, list(F)))
    import multiprocessing as mp
    with ProcessPoolExecutor(workers(), mp_context=mp.get_context("spawn")) as e: R = list(e.map(draws, jobs, chunksize=4))
    by = {}; [by.setdefault(k[:3], []).append(r) for r, k in zip(R, key)]; names = {k[0]: k[3] for k in key}; x = np.log2([v[0] for v in S.values()])
    for p, place in ((1, ""), (0, "_word")):
        O = {}
        for c in have:
            M = np.stack([np.median(by[c.name, s, p], 0) for s in S])                                # size, draw, component
            for j, n in enumerate(names[c.name]):
                y = M[:, :, j]; slope = np.polyfit(x, y, 1)[0]; O.setdefault(c.name, {})[n] = dict(sizes={s: dict(mid=float(np.median(y[i])), lo=float(np.quantile(y[i], .05)), hi=float(np.quantile(y[i], .95))) for i, s in enumerate(S)}, slope=float(np.median(slope)), rises=float((slope > 0).mean()))
                if p or c.name in ("number", "age", "temperature", "quality", "happiness"): print(f"{'word ' if not p else '     '}{c.name:20s} {n:5s}", *[f"{np.median(v):5.2f}" for v in y], f"  slope a doubling {np.median(slope):+.2f}  above 0 in {(slope > 0).mean():.0%}")
        json.dump(O, open(f"{HERE}/results/growth{'' if family == 'qwen' else '_' + family}{place}.json", "w"), indent=1)


if __name__ == "__main__": [main(f) for f in sys.argv[1:] or ["qwen"]]
