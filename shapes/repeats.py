"""How much of a readout is noise from the neighbours? The same sentences, packed into the shared windows in several orders.
    python -m shapes.repeats NAME [ALONE]      -> results/repeats_<name>.json       (CPU; recordings NAME, NAME-s1, NAME-s2, ... and NAME-mean, see record.py)
For every concept, at the word and behind it, median over the middle layers: the readout of every single order, their spread, the readout of the averaged states, and of the recording in which every sentence stood alone (ALONE)."""
import glob, json, os, re, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .concepts import ALL
from .geometry import gram
from .record import DATA, HERE, workers
from .survey import MID, one


def main(name, alone=None):
    S = sorted(f for f in glob.glob(f"{DATA}/{name}-s*.npz") if re.search(r"-s\d+\.npz$", f)); files = {"s0": f"{DATA}/{name}.npz", **{re.search(r"-(s\d+)\.npz$", f)[1]: f for f in S}, "mean": f"{DATA}/{name}-mean.npz", **({"alone": f"{DATA}/{alone}.npz"} if alone else {})}; Z = {k: np.load(f) for k, f in files.items()}; singles = [k for k in Z if k not in ("mean", "alone")]; jobs, key = [], []
    for c in ALL:
        for k, z in Z.items():
            if c.name not in z: continue
            x = z[c.name]
            for p in (0, 1):
                for i in [i for i, d in enumerate(z["layers"]) if MID[0] <= d <= MID[1]]: jobs.append((c.name, gram(x[:, :, p, i]))); key.append((c.name, ("word", "after")[p], k))
    with ProcessPoolExecutor(workers(), mp_context=mp.get_context("spawn")) as e: R = list(e.map(one, jobs, chunksize=8))
    by = {}; [by.setdefault(k, []).append(r) for r, k in zip(R, key)]; O = {}; f = lambda n, p, k, q, m: float(np.median([r[q][m] for r in by[n, p, k]]))
    for c in ALL:
        for p in ("word", "after"):
            for q in by[c.name, p, "s0"][0]: s = [f(c.name, p, k, q, "read") for k in singles]; O.setdefault(c.name, {}).setdefault(p, {})[q] = dict(single=s, sd=float(np.std(s, ddof=1)), p_single=[f(c.name, p, k, q, "p_read") for k in singles], **{k: (f(c.name, p, k, q, "read") if (c.name, p, k) in by else None) for k in ("mean", "alone")}, **{"p_" + k: (f(c.name, p, k, q, "p_read") if (c.name, p, k) in by else None) for k in ("mean", "alone")})
    print(f"{name}, {len(singles)} orders")
    for p in ("word", "after"):
        X = [r[p][q] for n, r in O.items() for q in r[p] if "control" not in n]; a = [x for x in X if x["alone"] is not None]; good = [x for x in X if x["mean"] > .3]
        flip = np.mean([0 < sum(v < .05 for v in x["p_single"]) < len(singles) for x in X]); line = f"{p:5s}: spread of one order around the mean (sd) {np.mean([x['sd'] for x in good]):.3f} (readouts above 0.3) | single {np.mean([np.mean(x['single']) for x in good]):.3f}, averaged states {np.mean([x['mean'] for x in good]):.3f} | p < 0.05 in some orders and not in others: {flip:.0%} of {len(X)}"
        if a: u = [x for x in a if x["alone"] > .3]; line += f" | against alone, mean distance: single {np.mean([np.mean(np.abs(np.array(x['single']) - x['alone'])) for x in u]):.3f}, averaged {np.mean([abs(x['mean'] - x['alone']) for x in u]):.3f}; level: single {np.mean([np.mean(x['single']) for x in u]):.3f} averaged {np.mean([x['mean'] for x in u]):.3f} alone {np.mean([x['alone'] for x in u]):.3f}"
        print(line)
    for n, r in O.items():
        for q, x in r["word"].items(): print(f"  {n:20s} {q:5s} single " + " ".join(f"{v:5.2f}" for v in x["single"]) + f" | averaged {x['mean']:5.2f} (p {x['p_mean']:.3f})" + (f" | alone {x['alone']:5.2f}" if x["alone"] is not None else ""))
    json.dump(O, open(f"{HERE}/results/repeats_{name}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
