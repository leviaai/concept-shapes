"""How many counterexamples does it take? The idea detector of idea.py, taught against sentences of 0, 1, 2 other concepts, tested on one it never met.
    python -m shapes.idea_many MODEL     -> results/many_<model>-strict.json: layer and penalty are chosen anew for every set of counterexamples, without the concepts left out
    (results/many_<model>.json, before 2027-01-01 11:43 UTC: layer and penalty of idea.py, chosen with all concepts)

  met n      number of other concepts among the counterexamples (every choice of them, the tested one never among them)
  opens      share of the tested concept's silent sentences on which the detector opens; the threshold is set on the counterexamples it was given (2 % of them, out of fold)
  found      share of the concept's own sentences, words, synonyms and ideas, on which it still opens"""
import itertools, json, sys
import numpy as np, torch
from . import idea as I
from .idea import EVERY, LAMS, TEACH, Sentences, cv, out_of_fold, run, teach
from .quality import wiki
from .record import HERE
from .steer import Lab


def main(model):
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in I.DEPTH}); name = model.split("/")[-1]; R = json.load(open(f"{HERE}/results/idea_{name}.json")); W = [t[:32] for t in wiki(lab.tok, 300, 200)]; O = {}; A = {n: [] for n in range(4)}; F = {n: [] for n in range(4)}
    for c in [c for c in R if "foreign" in R[c]]:
        S = Sentences(lab, c, W); states = run(lab, S.X, grab=L)[0]; best = {}; others = sorted(set(S.of) - {""}); pos = S.at("test", *EVERY); far = S.at("test", "foreign").tolist()
        for o in others:
            sel = torch.tensor([v for v in far if S.of[v] == o], device=0)
            if len(sel) < 20: continue
            for n in range(len(others)):
                for met in itertools.combinations([x for x in others if x != o], n):
                    out = set(others) - set(met)
                    if met not in best: best[met] = max((cv(S, states[:, i], TEACH["all"], lam, out), i, lam) for i in range(len(L)) for lam in LAMS)[1:]
                    i, lam = best[met]; M = states[:, i]; ix, y, w, g = teach(S, M, TEACH["all"], lam, without=out); s = g(torch.ones(len(ix), dtype=torch.bool, device=0)); t = out_of_fold(S, M, TEACH["all"], lam, without=out)[y < 0].quantile(.98); a, f = (float((s(M[x]) > t).double().mean()) for x in (sel, pos)); O.setdefault(c, {}).setdefault(o, []).append(dict(met=list(met), layer=L[i], lam=lam, opens=round(a, 3), found=round(f, 3), n=len(sel))); A[n].append(a); F[n].append(f)
        print(c, {o: [(len(r["met"]), r["opens"]) for r in v] for o, v in O.get(c, {}).items()}, flush=True)
    O["mean"] = {n: dict(opens=round(float(np.mean(A[n])), 3), found=round(float(np.mean(F[n])), 3), cases=len(A[n])) for n in A if A[n]}; print(model, "| other concepts met -> opens on one it never met:", O["mean"]); json.dump(O, open(f"{HERE}/results/many_{name}-strict.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
