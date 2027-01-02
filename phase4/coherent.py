"""Does a text still hang together? OLMo rates from 0 to 9 how well the sentences fit each other, and the English; and, as a check of the ruler, the same texts with their last sentence taken from another text about the same person and event asked the other way (spoilt on purpose).
    python -m phase4.coherent MODEL NAME "ARM;ARM" [texts an arm]      -> results/phase4/<model>/NAME_coherent.json"""
import json, random, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.judge import DIG, ENGLISH, Fast
from phase3.night.verdict import boot

FIT = ("Do the sentences of this text fit together, without one contradicting another? Answer with one digit from 0 (they contradict each other) to 9 (they fit together perfectly).", tuple(DIG[:10]))


def main(model, names, arms, n="384"):
    F = {}; [F.update({a: (json.load(open(p))["rows"], v) for a, v in json.load(open(p))["texts"].items()}) for p in (f"{HERE}/data/phase4/{short(model)}/{x}.json" for x in names.split(","))]; J = Fast(); g = random.Random(0); O = {}; cut = lambda t: re.split(r"(?<=[.!?])\s+", t.strip())
    def rate(T, e): P = J.ask(T, [[FIT, ENGLISH]] * len(T)); d = (P[:, :, :10] * np.arange(10)).sum(2) / P[:, :, :10].sum(2); return {q: boot(lambda i, j=j: d[i, j].mean(), e, 1000)[:3] for j, q in enumerate(("fit", "english"))} | dict(low=round(float((d[:, 0] < 5).mean()), 3)), d
    K = None
    for a in arms.split(";"):
        R, X = F[a]; ix = [(i, j) for i in range(len(R)) for j in range(len(X[i]))]; K = K or g.sample(ix, min(int(n), len(ix))); T = [X[i][j] for i, j in K]; e = np.array([R[i]["k"] for i, _ in K]); O[a], _ = rate(T, e); print(f"{a:50s}", O[a], flush=True)
        if a == "none|":                                                     # spoilt: the last sentence comes from the story with the other ending (rows stand in pairs)
            S = [" ".join(cut(X[i][j])[:-1] + cut(X[i ^ 1][j])[-1:]) for i, j in K]; O["spoilt on purpose"], _ = rate(S, e); print(f"{'spoilt on purpose':50s}", O["spoilt on purpose"], flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_coherent.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
