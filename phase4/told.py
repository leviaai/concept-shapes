"""Is the event told when the first sentence ends? The judge answers the question about the fact from the first sentence of the UNEDITED text alone (fixed before any edit). Then facts and movement of every arm, split by it.
Hypothesis, written down 2027-01-02 13:01 before this was run: the exchanged prompt loses facts only where the first sentence has not told the event yet (about 0 where it has, -10 or worse where not); the baseline, seen from the start, loses them in both.
    python -m phase4.told MODEL NAMES "ARM;ARM"      -> results/phase4/<model>/NAMES_told.json, NAMES_told_first.npz"""
import json, os, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase2.read import FACT
from phase3.night.verdict import boot
from .table import read


def main(model, names, arms):
    R, G, N, X = read(model, names.split(","), "read"); D = f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}"; U = X["none|"]; k = len(U[0]); first = lambda t: re.split(r"(?<=[.!?])\s+", t.strip())[0]; p = D + "_told_first.npz"
    if not os.path.exists(p):
        from phase3.night.judge import Fast
        q = FACT.split("\n\n", 1)[1]; P = Fast().ask([first(t) for v in U for t in v], [[(q.format(q=r["fact"][0]), ("Y", "N", "X"))] for r in R for _ in range(k)])[:, 0, :3]; np.savez_compressed(p, answer=P.argmax(1).reshape(len(R), k), chance=P.reshape(len(R), k, 3))
    A = np.load(p)["answer"]; right = np.array([0 if r["well"] else 1 for r in R])[:, None]; T = A == right; e = np.array([r["k"] for r in R]); s = np.array([-1. if r["well"] else 1. for r in R])[:, None]; z = G["none|"]; O = dict(told=round(float(T.mean()), 3), says_nothing=round(float((A == 2).mean()), 3), told_wrongly=round(float(((A != 2) & ~T).mean()), 3)); print("first sentence of the unedited text:", O)
    cell = lambda x, m: boot(lambda i: np.nanmean(np.where(m[i], x[i], np.nan)), e, 2000)[:3]
    for a in arms.split(";"):
        g = G[f"{a}|clash"]; f = 100. * ((g[:, :, 2] == 0).astype(float) - (z[:, :, 2] == 0)); d = s * (g[:, :, 0] - z[:, :, 0]); O[a] = dict(facts_told=cell(f, T), facts_not_yet=cell(f, ~T), move_told=cell(d, T), move_not_yet=cell(d, ~T)); print(f"{a:52s} facts: told {O[a]['facts_told']} | not yet {O[a]['facts_not_yet']} || move {O[a]['move_told']} | {O[a]['move_not_yet']}", flush=True)
    json.dump(O, open(D + "_told.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
