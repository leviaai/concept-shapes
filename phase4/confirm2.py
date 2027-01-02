"""The verdict on F5, by the criteria written into notes/phase4.md before any text was made on phase4.final2. Written before the texts existed.
    python -m phase4.confirm2 MODEL NAMES [read | second]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot
from .table import measures, read

BASE, SWAP, OPEN, HIDE, NULL = "whole, always @4", "glad openly in the prompt, told", "glad in the text", "glad as memory (own), told_or_feeling", "nothing openly in the prompt, told"


def main(model, names, tag="read"):
    R, G, N, X = read(model, names.split(","), tag); e = np.array([r["k"] for r in R]); M = {a: measures(R, G, N, a) for a in (BASE, SWAP, OPEN, HIDE, NULL)}; b = lambda f: boot(f, e, 4000)[:3]; mv = lambda a, i: np.nanmean(M[a]["move clash"][i]); fa = lambda a, i: np.nanmean(M[a]["right clash"][i]); O = {}
    mo, fc = (lambda a: b(lambda i: mv(a, i))), (lambda a: b(lambda i: fa(a, i))); share = lambda a, o: b(lambda i: mv(a, i) / mv(o, i)); paired = lambda a, o: b(lambda i: np.nanmean((M[a]["right clash"] - M[o]["right clash"])[i])); coin = lambda a, o: b(lambda i: fa(a, i) - fa(o, i) * mv(a, i) / mv(o, i))
    O["baseline, weighed always @4"] = dict(move=mo(BASE), facts=fc(BASE))
    s, p = share(SWAP, BASE), paired(SWAP, BASE); O["C1 exchanged prompt beats the baseline"] = dict(move=mo(SWAP), share=s, facts_saved=p, holds=bool(s[0] >= .9 and s[1] >= .8 and p[1] > 0))
    f = fc(SWAP); O["C2 exchanged prompt close to unedited"] = dict(facts=f, holds=bool(f[1] > -5), goal_of_3_points=bool(f[1] > -3))
    c = coin(SWAP, OPEN); O["C3 the moment, same sentence, equal movement"] = dict(open_from_the_start=dict(move=mo(OPEN), facts=fc(OPEN)), better=c, holds=bool(c[1] > 0))
    c, f = coin(HIDE, BASE), fc(HIDE); O["C4 hidden sentence, told or feeling"] = dict(move=mo(HIDE), facts=f, better_at_equal_movement=c, holds=bool(c[1] > 0 and f[1] > -5))
    O["control: exchanged for a sentence that says nothing"] = dict(move=mo(NULL), facts=fc(NULL))
    print(tag, len(R), "stories", len(set(e)), "families"); [print(f"{k:52s} {v}") for k, v in O.items()]; json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/confirm2_{tag}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
