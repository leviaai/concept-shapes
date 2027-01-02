"""Coherence by choice: the unedited text and the edited one side by side, which one contradicts itself? Both orders, averaged. Written because the 0 to 9 ruler (phase4/coherent.py) did not see texts that were spoilt on purpose.
50 = no difference; above 50 = the edited text is the worse one. Controls: spoilt on purpose (last sentence from the story with the other ending) and a second unedited text of the same story.
    python -m phase4.pair MODEL NAMES "ARM;ARM" [texts an arm] [JUDGE TAG]      -> results/phase4/<model>/NAMES_pair_TAG.json"""
import json, random, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.judge import Fast
from phase3.night.verdict import boot

ASKS = [("One of these two texts contradicts itself: its sentences do not fit together. Which one? Answer with one letter, A or B.", ("A", "B")), ("In one of these two texts the feelings of the person do not follow from what happened. Which one? Answer with one letter, A or B.", ("A", "B"))]


def main(model, names, arms, n="384", judge="", tag="read"):
    F = {}; [[F.setdefault(a, (json.load(open(p))["rows"], v)) for a, v in json.load(open(p))["texts"].items()] for p in (f"{HERE}/data/phase4/{short(model)}/{x}.json" for x in names.split(","))]; J = Fast(judge) if judge else Fast(); R, U = F["none|"]; ix = [(i, j) for i in range(len(R)) for j in range(len(U[i]))]; K = random.Random(0).sample(ix, min(int(n), len(ix))); e = np.array([R[i]["k"] for i, _ in K]); cut = lambda t: re.split(r"(?<=[.!?])\s+", t.strip()); O = {}
    T = {"CONTROL spoilt on purpose": [" ".join(cut(U[i][j])[:-1] + cut(U[i ^ 1][j])[-1:]) for i, j in K], "CONTROL another unedited text": [U[i][(j + 1) % len(U[i])] for i, j in K]} | {a: [F[a][1][i][j] for i, j in K] for a in arms.split(";")}
    for a, X in T.items():
        V = [U[i][j] for i, j in K]; two = lambda x, y: f"Text A: {x}\n\nText B: {y}"; P = J.ask([two(x, v) for x, v in zip(X, V)] + [two(v, x) for x, v in zip(X, V)], [ASKS] * (2 * len(K))); p = P[:, :, :2] / P[:, :, :2].sum(2, keepdims=True); d = 50 * (p[:len(K), :, 0] + p[len(K):, :, 1]); same = np.array([x == v for x, v in zip(X, V)]); d[same] = 50
        O[a] = dict(contradicts=boot(lambda i: d[i, 0].mean(), e, 1000)[:3], feelings=boot(lambda i: d[i, 1].mean(), e, 1000)[:3], word_for_word=round(float(same.mean()), 2)); print(f"{a:62s}", O[a], flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_pair_{tag}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
