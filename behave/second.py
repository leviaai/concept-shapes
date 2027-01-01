"""The main comparison of the final split with the second judge (OLMo-2-7B, translated to Nano's scale with fit-split texts, behave/olmo.py). It rated the degree only, so there is no damage here.
    python -m behave.second MODEL...     -> results/behave/<model>/second_judge.json"""
import json, sys
import numpy as np
from .fit import level
from .items import CONCEPTS, HERE
from .run import folder, rated, short


def pairs(R, a, b):
    """{concept: one mean difference of the error per source}, a minus b, paired by target and seed"""
    E = {(r["method"], r["concept"], r["id"], r["target"], r["seed"]): abs(level(r["y"]) - r["target"]) for r in R if r["target"] is not None and r["y"] is not None}; D = {}
    for (m, c, i, t, s), e in E.items():
        if m == a and (b, c, i, t, s) in E: D.setdefault(c, {}).setdefault(i, []).append(e - E[b, c, i, t, s])
    return {c: np.array([np.mean(v) for v in D[c].values()]) for c in CONCEPTS if c in D}


def interval(D, B=10000, seed=0): g = np.random.default_rng(seed); z = np.mean([v[g.integers(0, len(v), (B, len(v)))].mean(1) for v in D.values()], 0); return dict(mean=float(np.mean([v.mean() for v in D.values()])), lo=float(np.quantile(z, .025)), hi=float(np.quantile(z, .975)), by_concept={c: float(v.mean()) for c, v in D.items()})


def main(model):
    F = json.load(open(f"{HERE}/behave/frozen_{short(model)}.json")); O = dict(model=model, split="final", judge="OLMo-2-7B on Nano's scale", contrasts={}, error={}); J = dict(nano=rated(model, "final"), olmo=rated(model, "final-olmo")); ms = [m for m in dict.fromkeys(r["method"] for r in J["olmo"]) if m not in ("none", F["feedback"])]
    for j, R in J.items():
        O["error"][j] = {m: float(np.mean([abs(level(r["y"]) - r["target"]) for r in R if r["method"] == m and r["y"] is not None])) for m in [F["feedback"], *ms]}; print(short(model), j, {m: round(v, 2) for m, v in O["error"][j].items()})
        for m in ms: d = O["contrasts"].setdefault(f"{F['feedback']} minus {m}", {})[j] = interval(pairs(R, F["feedback"], m)); print(f"   {j} {F['feedback']} minus {m}: {d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", {c[:5]: round(v, 2) for c, v in d["by_concept"].items()})
    json.dump(O, open(f"{folder(model, 'results')}/second_judge.json", "w"), indent=1)


if __name__ == "__main__": [main(m) for m in sys.argv[1:]]
