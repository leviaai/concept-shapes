"""N23: with many texts of ONE story, how well do the slopes at A's words foretell the rating? That correlation is the efficiency of the best edit for this story: the ceiling.
    python -m phase3.night.ceiling MODEL OUT RUN        -> results/.../OUT_ceiling.json"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .directions import natural
from .geom import load
from .lexicon import tone
from .score import SPAN

LAM = (.03, .1, .3, 1., 3., 10.)


def foretold(K, f, n, folds=8, seed=0):
    """texts left out in folds; n of the others are used. -> best correlation over the ridge (the same for all folds)"""
    g = np.random.default_rng(seed); o = g.permutation(len(f)); P = np.zeros((len(LAM), len(f)))
    for i in range(folds):
        te = o[i::folds]; tr = np.setdiff1d(o, te); tr = g.permutation(tr)[:n]; A = K[np.ix_(tr, tr)]; m = A.mean(0); M = m.mean(); A = A - m[None] - m[:, None] + M; B = K[np.ix_(te, tr)]; B = B - B.mean(1, keepdims=True) - m[None] + M; w, U = np.linalg.eigh(A); s = np.trace(A) / len(tr); y = U.T @ (f[tr] - f[tr].mean())
        for j, l in enumerate(LAM): P[j, te] = B @ (U @ (y / (w + l * s)))
    return max(float(np.corrcoef(p, f)[0, 1]) for p in P)


def main(model, out, run):
    torch.set_num_threads(64); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{run}.json")); rows = F["rows"]; Z = load(model, out); J = Z["jobs"]; S = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float(); _, _, sc = natural(model, "n3"); src = np.array([rows[j["i"]]["src"] for j in J]); f = np.array([j["f"][0] for j in J], float); order = {}; lex = []
    for j in J: c = order[j["i"]] = order.get(j["i"], -1) + 1; r = rows[j["i"]]; lex.append(tone(F["texts"]["none|"][j["i"]][c], r["a"], r.get("b")))
    lex = np.array(lex, float); O = {}
    for what, cut in (("values", slice(1, None, 2)), ("all entries", slice(None))):
        x = (S[:, :, cut] * sc[cut, 0][None, None]).flatten(1); O[what] = {}
        for s in np.unique(src):
            i = np.nonzero((src == s) & ~np.isnan(f))[0]; X = x[i]; K = (X @ X.T).double().numpy(); q = {n: round(float(np.mean([foretold(K, f[i], n, seed=t) for t in range(3)])), 3) for n in (16, 32, 64, 128, 256, 440) if n <= len(i) * 7 / 8 - 1}; o = dict(texts=len(i), sd=round(float(f[i].std()), 2), foretold=q)
            if what == "values": l = lex[i]; ok = ~np.isnan(l); o["words with judge"] = round(float(np.corrcoef(l[ok], f[i][ok])[0, 1]), 2); o["foretold, words"] = round(foretold(K[np.ix_(ok, ok)], l[ok], 440), 3); z = np.random.default_rng(0).permutation(f[i]); o["ratings shuffled"] = round(foretold(K, z, 440), 3)
            O[what][int(s)] = o; print(what, int(s), o, flush=True)
        n = sorted({n for o in O[what].values() for n in o["foretold"]}); O[what + ", mean"] = {m: round(float(np.mean([o["foretold"][m] for o in O[what].values() if m in o["foretold"]])), 3) for m in n}; print(what, "mean over stories", O[what + ", mean"], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_ceiling.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
