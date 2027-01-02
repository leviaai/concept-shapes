"""Plain faults that no judge is needed for: letters of another script, a phrase said twice, length in words.
    python -m phase4.fluent MODEL NAME[,NAME]"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short

ODD = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def twice(t, n=6): w = t.lower().split(); g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]; return len(set(g)) < len(g)


if __name__ == "__main__":
    for n in sys.argv[2].split(","):
        X = json.load(open(f"{HERE}/data/phase4/{short(sys.argv[1])}/{n}.json"))["texts"]
        for a, v in X.items(): T = [t for s in v for t in s]; print(f"{n:4s} {a:48s} other script {100 * np.mean([bool(ODD.search(t)) for t in T]):5.2f} %  repeats {100 * np.mean([twice(t) for t in T]):4.1f} %  words {np.mean([len(t.split()) for t in T]):.0f}")
