"""Exploratory, after Y1: do the words commit the text with their number, or with the moment they name the feeling?
    python -m phase3.commit MODEL...
Rows are split by whether the first 32 tokens written under the other word already hold a feeling word of the side asked for. Words alone: all memory rebuilt clean."""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short, words
from .memory import share

W, c, _ = words(); STEM = {1: [w[:5] for w, v in zip(W, c[:, 0]) if v > 1.5], -1: [w[:5] for w, v in zip(W, c[:, 0]) if v < -1.5]}
named = lambda text, side: any(t.startswith(s) for t in re.findall(r"[a-z]+", text.lower()) for s in STEM[side])


def main(model):
    O = {}
    for task in ("again", "continue"):
        Z = np.load(f"{HERE}/results/phase3/{short(model)}/memory_{task}.npz"); T = json.load(open(f"{HERE}/data/phase3/{short(model)}/memory_{task}_texts.json")); way = Z["way"]; B = {t["i"]: t["begin"] for t in T if t["words"] == "w" and t["cell"] == "c|c"}; has = np.array([named(B[i], int(way[i])) if i in B else False for i in range(len(way))]); ok = (Z["c length"] >= 32) & (Z["w length"] >= 32); v = lambda h, k: Z[f"{h} 32 {k} cloze a"] * way
        for k, m in (("named", has & ok), ("not named yet", ~has & ok)):
            x, full = (v("w", "c|c") - v("c", "c|c"))[m], (v("w", "w|w") - v("c", "c|c"))[m]; O[f"{task}, {k}"] = dict(rows=int(m.sum()), words_alone=share(x, full), written_memory=share((v("w", "w|w") - v("w", "w|c"))[m], full)); print(short(model), task, k, O[f"{task}, {k}"])
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/commit.json", "w"), indent=1)


if __name__ == "__main__": [main(m) for m in sys.argv[1:]]
