"""Swing against nats for every edit that was written at two prices, and the efficiency foretold by the slopes of the unedited texts against the one found in the writing.
    python -m phase3.night.dose MODEL NAME OUT      -> results/.../NAME_dose.json"""
import json, sys
import numpy as np, torch
from scipy.stats import spearmanr
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .geom import centred, load
from .score import SPAN


def main(model, name, out):
    R0 = f"{HERE}/results/phase3/{short(model)}/night/"; F = f"{HERE}/data/phase3/{short(model)}/night/"; G, N = np.load(R0 + name + "_read.npz"), np.load(R0 + name + "_nats.npz"); R = json.load(open(F + name + ".json"))["rows"]; e = np.array([r["k"] for r in R]); E = torch.load(F + out + "_directions.pt"); Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]]; _, _, k, f, S, _ = centred(Z); torch.set_num_threads(48); z = np.nanmean(G["none|"][:, :, 0], 1); sd = np.sqrt(np.nanmean(np.nanvar(G["none|"][:, :, 0], 1, ddof=1))); O = {}; pa, fo = [], []
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+") and " @" in c):
        n, t = a.split(" @"); s = np.nanmean(G[a + "|+"][:, :, 0], 1) - np.nanmean(G[a + "|-"][:, :, 0], 1); kk = [N[f"{a}|{q}"].astype(float).sum(2).mean() for q in "+-"]; rt = sum(np.sqrt(2 * q) for q in kk); O[a] = dict(swing=over_events(lambda i: np.nanmean(s[i]), e), nats=[round(float(q), 2) for q in kk], efficiency=over_events(lambda i: np.nanmean(s[i]) / (sd * rt), e)); D = E.get(n, {}).get("D") if n.startswith(("mean difference", "head", "channel, mean", "v18.1, mean")) else None          # fitted edits have seen these texts: their forecast is made on other texts (foretell.py)
        if D is not None: q = torch.einsum("nrpd,prd->n", S, D.float()); O[a]["foretold"] = round(float(torch.corrcoef(torch.stack([q, f]))[0, 1]), 3); pa.append(O[a]["efficiency"][0]); fo.append(O[a]["foretold"])
        print(f"{a:38s}", O[a], flush=True)
    O["foretold against found"] = dict(n=len(pa), spearman=round(float(spearmanr(pa, fo)[0]), 2), pearson=round(float(np.corrcoef(pa, fo)[0, 1]), 2)); print(O["foretold against found"])
    for n in {a.split(" @")[0] for a in O if " @" in a}:
        v = sorted((a for a in O if a.startswith(n + " @")), key=lambda a: float(a.split("@")[1]))
        if len(v) > 1: print(f"{n:34s} swing x", round(O[v[-1]]["swing"][0] / O[v[0]]["swing"][0], 2), "for roots of nats x", round(sum(map(np.sqrt, O[v[-1]]["nats"])) / sum(map(np.sqrt, O[v[0]]["nats"])), 2))
    json.dump(O, open(R0 + name + "_dose.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
