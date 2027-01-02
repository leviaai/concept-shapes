"""The verdict on F1, by the criteria written into notes/phase4.md before the texts were rated. Written before the ratings existed.
    python -m phase4.confirm MODEL NAMES [read | second]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot
from .table import measures, read

BASE, GATE, GLAD, EARLY, BOTH = "whole, always @4", "whole, told_or_feeling @12", "glad as memory (own), told", "glad as memory (own), always", "hope as memory (own) and weighed @4, told_or_feeling"


def main(model, names, tag="read"):
    R, G, N, X = read(model, names.split(","), tag); e = np.array([r["k"] for r in R]); M = {a: measures(R, G, N, a) for a in (BASE, GATE, GLAD, EARLY, BOTH)}; b = lambda f: boot(f, e, 4000); mv, fa = "move clash", "right clash"; O = {}
    d = lambda a, o: b(lambda i: np.nanmean((M[a][fa] - M[o][fa])[i])); sh = lambda a: b(lambda i: np.nanmean(M[a][mv][i]) / np.nanmean(M[BASE][mv][i])); f = lambda a: b(lambda i: np.nanmean(M[a][fa][i]))
    O["baseline"] = dict(moved=b(lambda i: np.nanmean(M[BASE][mv][i]))[:3], facts=f(BASE)[:3])
    x, s = d(GATE, BASE), sh(GATE); O["H1 when: gated against always"] = dict(facts_saved=x[:3], share=s[:3], holds=bool(x[1] > 0 and s[0] >= .8))
    x, s = f(GLAD), sh(GLAD); O["H2 one write: very happy / unhappy"] = dict(facts=x[:3], share=s[:3], holds=bool(x[1] > -3 and s[0] >= .8))
    x = d(GLAD, EARLY); O["H3 when, same sentence"] = dict(facts_saved=x[:3], share_of_early=b(lambda i: np.nanmean(M[GLAD][mv][i]) / np.nanmean(M[EARLY][mv][i]))[:3], holds=bool(x[1] > 0))
    x, s = f(BOTH), sh(BOTH); O["H4 reason and light edit, gated"] = dict(facts=x[:3], share=s[:3], holds=bool(x[1] > -3 and s[0] >= 1))
    print(tag, len(R), "stories", len(set(e)), "families"); [print(f"{k:42s} {v}") for k, v in O.items()]; json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/confirm_{tag}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
