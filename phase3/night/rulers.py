"""Which rating should an edit be fitted to? For each ruler (judge, second judge, human word ratings, their means): the part of its variance inside stories that one edit for all can reach (REML), and how well an edit fitted to ruler x foretells ruler y on families left out.
    python -m phase3.night.rulers MODEL OUT RUN        processor only -> results/.../OUT_rulers.json"""
import json, os, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .lexicon import tone


def main(model, out, run):
    from .directions import natural
    from .geom import load
    from .herit import contrasts, kernels, reml
    from .score import SPAN
    torch.set_num_threads(24); R0 = f"{HERE}/results/phase3/{short(model)}/night/"; F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{run}.json")); rows, X = F["rows"], F["texts"]["none|"]; Z = load(model, out); keep = [j for j, t in enumerate(Z["jobs"]) if t["arm"] == "none|"]; J = [Z["jobs"][j] for j in keep]; _, _, sc = natural(model, "n3"); S = Z["S"][keep][:, [Z["roles"].index(r) for r in SPAN]][:, :, 1::2].float().sum(1); del Z["S"]; C = {}; at = []
    for j in J: c = C[j["i"]] = C.get(j["i"], -1) + 1; at.append((j["i"], c))
    at = np.array(at); Y = dict(judge=np.load(R0 + run + "_read.npz")["none|"][at[:, 0], at[:, 1], 0], words=np.array([tone(X[i][c], rows[i]["a"], rows[i].get("b")) for i, c in at], float))
    if os.path.exists(R0 + run + "_second.npz"): Y["second judge"] = np.load(R0 + run + "_second.npz")["none|"][at[:, 0], at[:, 1], 0]
    ok = np.all([~np.isnan(v) for v in Y.values()], 0); st = at[ok, 0]; k = np.array([rows[i]["k"] for i in st]); x = (S[torch.tensor(ok)] * sc[1::2, 0][None]); ch = torch.cat([x[:, l, h * 128:(h + 1) * 128] for l, h in ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3))], 1); x = x.flatten(1); inside = lambda v: v - np.array([v[st == s].mean() for s in range(st.max() + 1) if (st == s).any()])[np.unique(st, return_inverse=True)[1]]
    Y = {n: inside(v[ok]) for n, v in Y.items()}; Y = {n: v / v.std() for n, v in Y.items()}; z = lambda *a: (lambda m: m / m.std())(sum(Y[q] for q in a)); 
    if "second judge" in Y: Y["both judges"] = z("judge", "second judge"); Y["both judges and words"] = z("judge", "second judge", "words")
    Y["judge and words"] = z("judge", "words"); N = list(Y); O = dict(texts=int(ok.sum()), agreement={a: {b: round(float(np.corrcoef(Y[a], Y[b])[0, 1]), 2) for b in N} for a in N}); [print(f"{a:24s}", O["agreement"][a]) for a in N]; B = contrasts(st); fam = np.unique(k); g = np.random.default_rng(0); fo = {int(v): i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[int(v)] for v in k])
    for name, W in (("values", x), ("channel", ch)):
        K = (W @ W.T).double().numpy(); Ks = kernels(K, st, k, B); K = K / K.diagonal().mean(); O[name] = {}
        for a in N:
            v, se, ll = reml(np.concatenate([q.T @ Y[a][i] for i, q in B]), Ks[:2]); P = np.zeros(len(k))
            for i in range(6): te, tr = fold == i, fold != i; P[te] = K[np.ix_(te, tr)] @ np.linalg.solve(K[np.ix_(tr, tr)] + 8. * np.eye(tr.sum()), Y[a][tr])
            O[name][a] = dict(part=round(float(v[0]), 3), se=round(float(se[0]), 3), ceiling=round(float(v[0] ** .5), 2), family=round(float(v[1]), 3), foretells={b: round(float(np.corrcoef(P, Y[b])[0, 1]), 3) for b in N}); print(name, "| fitted to", a, O[name][a], flush=True)
    json.dump(O, open(R0 + out + "_rulers.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
