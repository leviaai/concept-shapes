"""Is an arm better than simply less of the baseline? Two comparators at EQUAL movement, resampled by family together with the movement itself:
  coin   the baseline used on a share of the texts only (share = movement of the arm / movement of the baseline): always available, for every method
  dial   the baseline turned down: straight line between the two measured strengths around the arm's movement (unedited = 0, 0)
    python -m phase4.equal MODEL NAMES "BASELINE[;WEAKER BASELINE ...]" "ARM;ARM" [read | second]      -> results/phase4/<model>/NAMES_equal_TAG.json. Written after F1 was seen: exploratory."""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot
from .table import measures, read


def main(model, names, bases, arms, tag="read", out="equal"):
    R, G, N, X = read(model, names.split(","), tag); e = np.array([r["k"] for r in R]); K = bases.split(";"); M = {a: measures(R, G, N, a) for a in dict.fromkeys(K + arms.split(";"))}; mv = lambda a, i: np.nanmean(M[a]["move clash"][i]); fa = lambda a, i: np.nanmean(M[a]["right clash"][i]); O = {}
    def dial(m, i): P = sorted([(0., 0.)] + [(mv(k, i), fa(k, i)) for k in K]); x, y = zip(*P); return np.interp(m, x, y)
    for a in arms.split(";"):
        r = O[a] = dict(move=boot(lambda i: mv(a, i), e, 2000)[:3], facts=boot(lambda i: fa(a, i), e, 2000)[:3], coin=boot(lambda i: fa(a, i) - fa(K[0], i) * mv(a, i) / mv(K[0], i), e, 2000)[:3])
        if len(K) > 1: r["dial"] = boot(lambda i: fa(a, i) - dial(mv(a, i), i), e, 2000)[:3]
        print(f"{a:54s} move {r['move']} facts {r['facts']} | points of facts better at equal movement: coin {r['coin']}" + (f" dial {r['dial']}" if "dial" in r else ""), flush=True)
    json.dump(dict(baselines=K, arms=O), open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_{out}_{tag}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
