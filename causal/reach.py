"""Can it be told before writing how far a source can be moved? (CPU, ratings that exist: calibration split of the benchmark.)
    python -m causal.reach MODEL...     -> results/causal/reach_<model>.json

Per source, over the strengths inside the limits: `range` = mean rating at the three strongest pushes up minus at the three strongest down, `up` and `down` = those means themselves (where it ends).
Known before the steered answer: `start` (the reader on the source), its distance from the middle of the scale, and from ONE plain answer: the share of tokens on which the gate opens, the reader at its end.
Ridge on each concept alone, every source forecast from the others (leave one out). Skill = 1 - squared error / squared error of the concept's mean (also leave one out): 0 = no better than the mean.
`limit` = how well a second, equal set of ratings would do: correlation of the outcome from every other strength with the outcome from the rest"""
import json, os, sys
import numpy as np
from behave.fit import level
from behave.items import CONCEPTS
from behave.run import calibration, rated, short
from shapes.record import HERE

SETS = {"start": ("start", "edge"), "gate": ("open",), "plain answer": ("open", "read_end"), "all": ("start", "edge", "open", "read_end")}


def skill(X, y, lam=3.):
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6); e = []; z = []
    for i in range(len(y)):
        k = np.arange(len(y)) != i; m, mx = y[k].mean(), X[k].mean(0); w = np.linalg.solve((X[k] - mx).T @ (X[k] - mx) + lam * np.eye(X.shape[1]), (X[k] - mx).T @ (y[k] - m)); e.append(m + (X[i] - mx) @ w - y[i]); z.append(m - y[i])
    return np.array(e), np.array(z)


def main(model):
    S = json.load(open(f"{HERE}/behave/settings_{short(model)}.json")); plain = {r["id"]: r for r in rated(model, "calibrate") if r["method"] == "none"}; O = dict(model=model, split="calibration", judge="Mistral-5-Nano"); pool = {}
    rng = np.random.default_rng(0); ends = lambda v, k: (np.mean([y for _, y in v[-k:]]), np.mean([y for _, y in v[:k]]))
    for c in CONCEPTS:
        by = {}; [by.setdefault(r["id"], []).append((r["u"], level(r["y"]))) for r in calibration(model, c, S[c])]; F, Y, H = [], [], []
        for i, v in by.items():
            v = sorted(v); p = plain[i]; F.append(dict(start=p["start"], edge=abs(p["start"] - 4.5), open=p["open"], read_end=p["read_end"])); u, d = ends(v, 3); Y.append((u - d, u, d)); H.append([(lambda a, b: a - b)(*ends(w, 2)) for w in (v[::2], v[1::2])])
        Y = np.array(Y); O[c] = dict(sources=len(Y), range_mean=float(Y[:, 0].mean()), range_sd=float(Y[:, 0].std()), stuck=float((np.abs(Y[:, 0]) < 1).mean()), limit=float(np.corrcoef(np.array(H).T)[0, 1]))
        for j, out in enumerate(("range", "up", "down")):
            for s, names in SETS.items(): e, z = skill(np.array([[f[n] for n in names] for f in F]), Y[:, j]); pool.setdefault((out, s), []).append((e, z)); O[c][f"{out} from {s}"] = float(1 - (e ** 2).sum() / (z ** 2).sum())
        print(f"{short(model)} {c:12s} range {O[c]['range_mean']:.1f} +- {O[c]['range_sd']:.1f}, under 1 point {O[c]['stuck']:.0%}, limit r {O[c]['limit']:.2f} | " + "  ".join(f"{k} {v:+.2f}" for k, v in O[c].items() if " from " in k), flush=True)
    for k, v in pool.items():
        e, z = (np.concatenate(x) for x in zip(*v)); n = len(e); b = [1 - (e[i] ** 2).sum() / (z[i] ** 2).sum() for i in rng.integers(0, n, (4000, n))]; O.setdefault("four concepts", {})[" from ".join(k)] = dict(skill=float(1 - (e ** 2).sum() / (z ** 2).sum()), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)))
    print(f"{short(model)} four concepts:", {k: f"{v['skill']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]" for k, v in O["four concepts"].items()})
    os.makedirs(f"{HERE}/results/causal", exist_ok=True); json.dump(O, open(f"{HERE}/results/causal/reach_{short(model)}.json", "w"), indent=1)


if __name__ == "__main__": [main(m) for m in sys.argv[1:]]
