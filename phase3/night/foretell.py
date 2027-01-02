"""N4c: can the unedited model's own texts foretell what an edit will do to the writing, for each edit and for each story? No edited text is used for the forecast.
    python -m phase3.night.foretell MODEL SCORES RUN DIRECTIONS      e.g. n4p n4 n3
forecast of an edit D at strength x, story c:  x Cov_c( f, <s, D> )   over the 16 unedited texts of c;  efficiency: correlation inside stories"""
import json, sys
import numpy as np, torch
from scipy.stats import spearmanr
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .geom import centred, load
from .score import ROLES, SPAN


def main(model, scores, run, dirs):
    F = f"{HERE}/data/phase3/{short(model)}/night/"; D = f"{HERE}/results/phase3/{short(model)}/night/"; Z = load(model, scores); Z["S"] = Z["S"][:, [ROLES.index(r) for r in SPAN]]; ix, story, k, f, S, n = centred(Z); E = torch.load(F + dirs + "_directions.pt"); G, N = np.load(D + run + "_read.npz"), np.load(D + run + "_nats.npz"); R = json.load(open(F + run + ".json"))["rows"]; e = np.array([r["k"] for r in R]); sd = float(np.sqrt(np.nanmean(np.nanvar(G["none|"][:, :, 0], 1, ddof=1)))); O = {}; P, A = [], []; c = torch.stack([story == i for i in range(len(R))]).float(); c = c / c.sum(1, keepdim=True).clamp(min=1)
    spread = (c @ f ** 2).sqrt().numpy()
    for a in dict.fromkeys(q[:-2] for q in G.files if q.endswith("|+") and " @" in q):
        name = a.split(" @")[0]
        if "D" not in E.get(name, {}): continue
        q = torch.einsum("nrpd,prd->n", S, E[name]["D"].float()); rho = lambda i, fam=k.numpy(): float(np.corrcoef(q[i], f[i])[0, 1]); cov = (c @ (q * f)).numpy(); u, d = (np.nanmean(G[f"{a}|{s}"][:, :, 0], 1) for s in "+-"); w = u - d; ok = ~np.isnan(w); nats = float(np.mean([N[f"{a}|{s}"].astype(float).sum(2).mean() for s in "+-"])); O[a] = dict(efficiency_foretold=over_events(lambda i: float(np.corrcoef(q[i], f[i])[0, 1]), k.numpy()), swing=over_events(lambda i: np.nanmean(w[i]), e), efficiency_found=over_events(lambda i: np.nanmean(w[i]) / 2 / (sd * (2 * nats) ** .5), e), stories_spearman=round(float(spearmanr(cov[ok], w[ok])[0]), 2), stories_spearman_spread=round(float(spearmanr(spread[ok], w[ok])[0]), 2), nats=round(nats, 2)); P.append(O[a]["efficiency_foretold"][0]); A.append(O[a]["efficiency_found"][0]); print(f"{a:40s}", O[a], flush=True)
    O["across edits"] = dict(n=len(P), pearson=round(float(np.corrcoef(P, A)[0, 1]), 2), spearman=round(float(spearmanr(P, A)[0]), 2)); print(O["across edits"]); json.dump(O, open(D + run + "_foretold.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
