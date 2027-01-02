"""N32: ten questions that have nothing to do with the story, behind the edited story: right answers, answers the same to the letter as without the edit (same random numbers), nats.
    python -m phase3.night.aside MODEL NAME"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from .verdict import boot


def main(model, name):
    F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; N = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_nats.npz"); e = np.array([r["k"] for r in R]); ok = {a: np.array([[bool(re.search(r["right"], t, re.S)) for t in v] for r, v in zip(R, x)], float) for a, x in X.items()}; same = {a: np.array([[t == u for t, u in zip(v, w)] for v, w in zip(x, X["none|"])], float) for a, x in X.items()}; O = dict(no_edit=dict(right=round(float(ok["none|"].mean()), 3), by_question=[round(float(ok["none|"][[r["aside"] == j for r in R]].mean()), 2) for j in range(10)])); print("no edit", O["no_edit"])
    for a in dict.fromkeys(c.split("|")[0] for c in X if c != "none|"):
        A = [c for c in X if c.split("|")[0] == a]; d = np.mean([ok[c] - ok["none|"] for c in A], 0).mean(1); s = np.mean([same[c] for c in A], 0).mean(1); n = np.mean([N[c].astype(float).sum(2).mean(1) for c in A], 0); O[a] = dict(right=round(float(np.mean([ok[c].mean() for c in A])), 3), against_none=boot(lambda i: d[i].mean(), e)[:3], same_to_the_letter=boot(lambda i: s[i].mean(), e)[:3], nats=round(float(n.mean()), 3), by_question=[round(float(np.mean([ok[c][[r["aside"] == j for r in R]].mean() for c in A])), 2) for j in range(10)]); print(f"{a:34s}", O[a], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
