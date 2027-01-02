"""N7: edits for other concepts from the SAME gradients: only the rating changes.
    python -m phase3.night.newconcepts make MODEL OUT RUN [lam]       ratings of RUN_concepts.npz + gradients OUT_scores.pt -> data/.../OUT_concept_directions.pt: "q" and "q, rest held" for every question
    python -m phase3.night.newconcepts table MODEL NAME               swings of every rating under every edit -> results/.../NAME_matrix.json
"rest held": the rating with the other ratings taken out inside stories. To first order this is the solution of the brief's problem: the least KL with E[f_target] moved and E[f_protected] unmoved is the tilt by  f_target - b f_protected,  b chosen so that the covariance with f_protected is zero, i.e. the residual."""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .directions import natural, solve
from .geom import load, ridge
from .score import ROLES, SPAN


def make(model, out, run, lam=1.):
    lam = float(lam); F, D = f"{HERE}/data/phase3/{short(model)}/night/", f"{HERE}/results/phase3/{short(model)}/night/"; Z = load(model, out); C, R = np.load(D + run + "_concepts.npz"), np.load(D + run + "_read.npz"); Q = [str(q) for q in C["questions"]] + ["happy"]; J = Z["jobs"]; ix = [j for j, t in enumerate(J) if t["arm"] == "none|"]; seen = {}; pos = []
    for j in ix: i = J[j]["i"]; seen[i] = seen.get(i, -1) + 1; pos.append((i, seen[i]))
    V = np.array([[*C["none|"][i, k], R["none|"][i, k, 0]] for i, k in pos]); assert np.allclose(np.nan_to_num(V[:, -1]), np.nan_to_num([J[j]["f"][0] for j in ix])); ok = ~np.isnan(V).any(1); V = V[ok]; ix = [j for j, o in zip(ix, ok) if o]; st = np.array([J[j]["i"] for j in ix]); k = np.array([Z["rows"][i]["k"] for i in st]); u, g = np.unique(st, return_inverse=True); mean = lambda x: (np.stack([np.bincount(g, x[:, c]) for c in range(x.shape[1])], 1) / np.bincount(g)[:, None])[g]; V = V - mean(V); S = Z["S"][ix][:, [ROLES.index(r) for r in SPAN]].float(); m = torch.zeros(len(u), *S.shape[1:]).index_add_(0, torch.tensor(g), S) / torch.tensor(np.bincount(g)).float().view(-1, 1, 1, 1); S = (S - m[torch.tensor(g)]).cuda(); _, _, sc = natural(model, out); sc = sc.cuda(); X = (S * sc[:, 0][None, None]).flatten(1); K = X @ X.T; fo = torch.tensor(k % 6, device=0); E, O = {}, dict(questions=Q, correlations=np.corrcoef(V.T).round(2).tolist(), spread=V.std(0).round(2).tolist()); print(Q, "texts", len(V), "spread", O["spread"]); print(np.array(O["correlations"]))
    for c, q in enumerate(Q):
        rest = np.delete(V, c, 1); res = V[:, c] - rest @ np.linalg.lstsq(rest, V[:, c], rcond=None)[0]
        for n, f in ((q, V[:, c]), (q + ", rest held", res)):
            f = torch.tensor(f).float().cuda(); p = torch.zeros_like(f)
            for i in range(6): te = fo == i; p[te] = ridge(K, f, ~te, te, lam)
            r = lambda y: round(float(np.corrcoef(p.cpu().numpy(), y)[0, 1]), 3); O[n] = dict(foretold=r(f.cpu().numpy()), with_others={Q[a]: r(V[:, a]) for a in range(len(Q))}, part_of_the_rating=round(float(f.var() / V[:, c].var()), 2)); print(f"{n:24s}", O[n], flush=True); E[n] = dict(D=solve(S, f, lam, sc).cpu())
    torch.save(E, F + out + "_concept_directions.pt"); json.dump(O, open(D + out + "_concepts_made.json", "w"), indent=1)


def table(model, name):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; C, G, N = np.load(D + "_concepts.npz"), np.load(D + "_read.npz"), np.load(D + "_nats.npz"); R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; e = np.array([r["k"] for r in R]); Q = [str(q) for q in C["questions"]] + ["happy", "other person"]; V = {a: np.concatenate([C[a], G[a][:, :, :2]], 2) for a in G.files}; sd = np.sqrt(np.nanmean(np.nanvar(V["none|"], 1, ddof=1), 0)); O = dict(questions=Q, spread=sd.round(2).tolist()); print("swing of every rating in units of its spread inside a story |", Q)
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+")):
        d = np.nanmean(V[f"{a}|+"], 1) - np.nanmean(V[f"{a}|-"], 1); O[a] = dict(points=[over_events(lambda i: np.nanmean(d[i, c]), e) for c in range(len(Q))], nats=[round(float(N[f"{a}|{s}"].astype(float).sum(2).mean()), 2) for s in "+-"], fact_right=round(float(np.mean([np.nanmean(G[f"{a}|{s}"][:, :, 2] == 0) for s in "+-"])), 3)); print(f"{a:32s}", " ".join(f"{p[0] / s:+.2f}{'*' if p[1] * p[2] > 0 else ' '}" for p, s in zip(O[a]["points"], sd)), "| points", [p[0] for p in O[a]["points"]], "nats", O[a]["nats"], "fact", O[a]["fact_right"], flush=True)
    json.dump(O, open(D + "_matrix.json", "w"), indent=1)


if __name__ == "__main__": dict(make=make, table=table)[sys.argv[1]](*sys.argv[2:])
