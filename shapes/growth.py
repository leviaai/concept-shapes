"""python -m shapes.growth   do shapes change with the size of the model?  -> results/growth.json
Qwen2.5, five sizes, the same sentences. Strength of line and bend behind the value, median over the layers from 40 % to 80 %. Interval: 200 draws of the 24 templates (halves of a draw share none).
rise: slope against log2(parameters), and in how many of the draws it is above 0."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from .concepts import ALL
from .geometry import components, gram
from .record import DATA, HERE
from .survey import MID

SIZES = {"0.5B": .494, "1.5B": 1.54, "3B": 3.09, "7B": 7.62, "14B": 14.8}


def draws(a):
    K, F, n = a; rng = np.random.default_rng(0); T, V = K.shape[:2]; out = []   # the same draws for every model
    for _ in range(n):
        o = rng.permutation(T); A, B = rng.choice(o[:T // 2], T // 2), rng.choice(o[T // 2:], T // 2); G = K[A][:, :, B].mean((0, 2)); G = (G + G.T) / 2; G = G - G.mean(0) - G.mean(1)[:, None] + G.mean()
        out.append([np.trace(f.T @ G @ f) / f.shape[1] / (np.trace(G) / (V - 1)) for f in F])
    return np.array(out)


def main():
    jobs, key = [], []
    for s in SIZES:
        Z = np.load(f"{DATA}/Qwen2.5-{s}-Instruct.npz"); L = Z["layers"]; mid = [i for i, d in enumerate(L) if MID[0] <= d <= MID[1]]
        for c in ALL:
            x = Z[c.name]; F = components(c.coord, c.period, c.cyclic)
            for i in mid: jobs.append((gram(x[:, :, 1, i]), list(F.values()), 200)); key.append((c.name, s, list(F)))
    import multiprocessing as mp
    with ProcessPoolExecutor(24, mp_context=mp.get_context("spawn")) as e: R = list(e.map(draws, jobs, chunksize=4))
    O = {}; x = np.log2(list(SIZES.values()))
    for c in ALL:
        names = next(k[2] for k in key if k[0] == c.name); M = np.stack([np.median([r for r, k in zip(R, key) if k[:2] == (c.name, s)], 0) for s in SIZES])      # size, draw, component
        for j, n in enumerate(names):
            y = M[:, :, j]; slope = np.polyfit(x, y, 1)[0]; O.setdefault(c.name, {})[n] = dict(sizes={s: dict(mid=float(np.median(y[i])), lo=float(np.quantile(y[i], .05)), hi=float(np.quantile(y[i], .95))) for i, s in enumerate(SIZES)}, slope=float(np.median(slope)), rises=float((slope > 0).mean()))
            print(f"{c.name:20s} {n:5s}", *[f"{np.median(v):5.2f}" for v in y], f"  slope a doubling {np.median(slope):+.2f}  above 0 in {(slope > 0).mean():.0%}")
    json.dump(O, open(HERE + "/results/growth.json", "w"), indent=1)


if __name__ == "__main__": main()
