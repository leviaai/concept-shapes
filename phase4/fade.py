"""Does a single write last? Judge-free: valence, as rated by people, of the strong words in the first sentence, then in the second, middle and last part of what follows; movement the way asked, against the unedited text with the same random numbers.
    python -m phase4.fade MODEL NAMES "ARM;ARM"      -> results/phase4/<model>/NAMES_fade.json"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot
from .words import tone


def parts(t):
    S = re.split(r"(?<=[.!?])\s+", t.strip()); r = S[1:]; c = [round(len(r) * q / 3) for q in range(4)]
    return [S[0]] + [" ".join(r[c[q]:c[q + 1]]) for q in range(3)]


def main(model, names, arms):
    X, R = {}, None
    for n in names.split(","): F = json.load(open(f"{HERE}/data/phase4/{short(model)}/{n}.json")); R = F["rows"]; [X.setdefault(a, v) for a, v in F["texts"].items()]
    e = np.array([r["k"] for r in R]); s = np.array([-1. if r["well"] else 1. for r in R]); V = {a: np.array([np.nanmean([[tone(p) for p in parts(t)] for t in v], 0) for v in X[a]]) for a in ["none|"] + [f"{a}|clash" for a in arms.split(";")]}; O = {}; print("movement in: first sentence | then, in thirds of the rest")
    for a in arms.split(";"): d = s[:, None] * (V[f"{a}|clash"] - V["none|"]); O[a] = [boot(lambda i: np.nanmean(d[i, q]), e, 1000)[:3] for q in range(4)]; print(f"{a:54s}", O[a], flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_fade.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
