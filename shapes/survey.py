"""python -m shapes.survey MODEL ...   every concept of a recording, at both places and every layer -> results/shapes_<model>.json
The headline is the median over the layers between 40 % and 80 % of the depth, fixed beforehand: no layer is picked because it looks good."""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .concepts import ALL, BY_NAME
from .geometry import analyse, gram
from .record import DATA, HERE

MID = (.4, .8)


def one(a):
    name, K = a; c = BY_NAME[name]; return analyse(K, c.coord, c.period, c.cyclic, shuffles=300)


def main(model):
    Z = np.load(f"{DATA}/{model}.npz"); L = Z["layers"].tolist(); jobs = []
    for c in ALL:
        x = Z[c.name]; jobs += [(c.name, gram(x[:, :, p, i])) for p in range(2) for i in range(len(L))]
    import multiprocessing as mp
    with ProcessPoolExecutor(24, mp_context=mp.get_context("spawn")) as e: R = iter(list(e.map(one, jobs, chunksize=8)))
    out = {}; mid = [i for i, d in enumerate(L) if MID[0] <= d <= MID[1]]
    for c in ALL:
        out[c.name] = dict(kind=c.kind)
        for p in ("word", "after"):
            r = [next(R) for _ in L]; out[c.name][p] = {k: dict(**{m: float(np.median([r[i][k][m] for i in mid])) for m in ("strength", "share", "read")}, p=float(np.median([r[i][k]["p"] for i in mid])), p_read=float(np.median([r[i][k]["p_read"] for i in mid])), layers=[dict(depth=d, **x[k]) for d, x in zip(L, r)]) for k in r[0]}
    json.dump(out, open(f"{HERE}/results/shapes_{model}.json", "w"), indent=1); show(model, out)


def show(model, out):
    print(f"\n{model}: strength (1 = as a random order) / readout of an unseen value, * p < 0.05\n{'':20s} {'at the word':^44s}   {'after it':^44s}\n{'':20s} " + "   ".join(" ".join(f"{k:^14s}" for k in ("line", "bend", "ring")) for _ in range(2)))
    for n, x in out.items(): print(f"{n:20s} " + "   ".join(" ".join(f"{x[p][k]['strength']:4.1f}{'*' if x[p][k]['p'] < .05 else ' '}/{x[p][k]['read']:5.2f}{'*' if x[p][k]['p_read'] < .05 else ' '} " if k in x[p] else " " * 14 for k in ("line", "bend", "ring")) for p in ("word", "after")))


if __name__ == "__main__":
    [main(m) for m in sys.argv[1:]]
