"""Do some texts go the wrong way? (CPU, ratings that exist: calibration split of the benchmark.) An average curve that rises says nothing about single sources (Tan et al., arXiv 2407.12404).
    python -m causal.wrong_way MODEL...     -> results/causal/wrong_way_<model>.json

For every source the rank correlation between strength and rating over the strengths inside the limits (about 9 to 13 texts). Chance: the ratings of a source shuffled over its strengths, 2000 times. `against`: sources with a negative correlation; `firmly`: below what 2.5 % of the shuffles of that source give"""
import json, os, sys
import numpy as np
from scipy.stats import rankdata
from behave.fit import level
from behave.items import CONCEPTS
from behave.run import calibration, short
from shapes.record import HERE


def rho(u, y): a, b = rankdata(u), rankdata(y); a, b = a - a.mean(), b - b.mean(); s = np.sqrt((a @ a) * (b @ b)); return float(a @ b / s) if s > 0 else 0.


def main(model):
    S = json.load(open(f"{HERE}/behave/settings_{short(model)}.json")); O = dict(model=model, split="calibration", judge="Mistral-5-Nano"); rng = np.random.default_rng(0)
    for c in CONCEPTS:
        R = calibration(model, c, S[c]); by = {}; [by.setdefault(r["id"], []).append((r["u"], level(r["y"]))) for r in R]; P = []
        for i, v in by.items(): u, y = map(np.array, zip(*v)); z = [rho(u, rng.permutation(y)) for _ in range(2000)] if y.std() else [0.]; r = rho(u, y); P.append(dict(id=i, n=len(v), rho=r, firm=bool(r < np.quantile(z, .025)), chance=float(np.mean(np.array(z) < 0)), start=float(np.mean(y[u == 0])) if (u == 0).any() else None, never_open=len({r["text_sha"] for r in R if r["id"] == i}) == 1))
        q = np.array([p["rho"] for p in P]); O[c] = dict(sources=len(P), median=float(np.median(q)), against=float((q < 0).mean()), not_moved=float((q == 0).mean()), firmly=float(np.mean([p["firm"] for p in P])), against_by_chance=float(np.mean([p["chance"] for p in P])), rows=P); print(f"{short(model)} {c:12s} {len(P)} sources, median rho {O[c]['median']:+.2f}, against {O[c]['against']:.0%} (by chance {O[c]['against_by_chance']:.0%}), firmly {O[c]['firmly']:.0%}, not moved at all {O[c]['not_moved']:.0%}", flush=True)
    os.makedirs(f"{HERE}/results/causal", exist_ok=True); json.dump(O, open(f"{HERE}/results/causal/wrong_way_{short(model)}.json", "w"), indent=1)


if __name__ == "__main__": [main(m) for m in sys.argv[1:]]
