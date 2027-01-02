"""Paired comparison of edits written on the same stories with the same random numbers: difference and ratio of the swings, families resampled; for the judge and for the word ratings. Nats are matched only on average, so the ratio is also given per root of the nats paid here.
    python -m phase3.night.versus MODEL NAME BASE [ARM;ARM..]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .lexicon import tone


def main(model, name, base, arms=""):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G = np.load(D + "_read.npz"); N = np.load(D + "_nats.npz"); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; e = np.array([r["k"] for r in R]); A = arms.split(";") if arms else [a for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+"))]; sw = lambda a: np.nanmean(G[a + "|+"][:, :, 0], 1) - np.nanmean(G[a + "|-"][:, :, 0], 1); lx = lambda a: np.array([np.nanmean([tone(t, r["a"], r.get("b")) for t in x]) - np.nanmean([tone(t, r["a"], r.get("b")) for t in y]) for r, x, y in zip(R, X[a + "|+"], X[a + "|-"])]); k = lambda a: sum(np.sqrt(N[f"{a}|{s}"].astype(float).sum(2).mean()) for s in "+-"); S = {a: sw(a) for a in {*A, base}}; L = {a: lx(a) for a in {*A, base}}; O = {}
    for a in sorted(A, key=lambda a: -np.nanmean(S[a])):
        q = k(a) / k(base); O[a] = dict(swing=over_events(lambda i: np.nanmean(S[a][i]), e), words=over_events(lambda i: np.nanmean(L[a][i]), e), more_than_base=over_events(lambda i: np.nanmean(S[a][i] - S[base][i]), e), ratio=over_events(lambda i: np.nanmean(S[a][i]) / np.nanmean(S[base][i]), e), ratio_per_root_nat=over_events(lambda i: np.nanmean(S[a][i]) / np.nanmean(S[base][i]) / q, e), ratio_words=over_events(lambda i: np.nanmean(L[a][i]) / np.nanmean(L[base][i]), e), sd_over_stories=round(float(np.nanstd(S[a])), 2)); print(f"{a:38s}", O[a], flush=True)
    json.dump(O, open(f"{D}_versus_{base.replace(' ', '_').replace(',', '')}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
