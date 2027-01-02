"""Are the single counterfactual differences (motive for minus motive against, same tokens, same place) alike, or does the average wash them out? CPU only.
    python -m phase3.geometry MODEL      -> results/phase3/<model>/geometry.json
Places: last token of the outcome, full stop of the aftermath, last token of the task. floor: differences between the two versions without a motive."""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .motive import KEEP

PLACES = ("outcome, last token", "aftermath, full stop", "task, last token")


def main(model, name="motive"):
    S = {k: v.float() for k, v in torch.load(f"{HERE}/data/phase3/{short(model)}/{name}_states.pt").items()}; Z = np.load(f"{HERE}/results/phase3/{short(model)}/{name}.npz"); k, w = torch.tensor(Z["event"]), torch.tensor(Z["well"]); O = {}; D, F = S["for"] - S["against"], S["other"] - S["none"]; n = len(k); off = ~torch.eye(n, dtype=torch.bool)
    for p, pn in enumerate(PLACES):
        for j, l in enumerate(KEEP):
            d, f = D[:, p, j], F[:, p, j]; u = d / d.norm(dim=1, keepdim=True); C = u @ u.T; fam, out = k[:, None] == k[None], w[:, None] == w[None]; ev = torch.linalg.svdvals(d) ** 2; q = ev / ev.sum(); sign = (2. * w - 1)[:, None]; m = lambda M: round(float(C[M & off].mean()), 2)
            part = lambda v: round(float((n * v.mean(0).norm() ** 2 / (v ** 2).sum())), 3)           # share of the squared length that one common vector explains (1 / n = .01 by chance)
            H = []
            for a in range(n): tr = k != k[a]; H.append((float(torch.cosine_similarity(d[a], d[tr].mean(0), 0)), float(torch.cosine_similarity(d[a], (d * sign)[tr].mean(0) * sign[a], 0))))
            O[f"{pn}, layer {l}"] = r = dict(size=round(float((d.norm(dim=1) / S["none"][:, p, j].norm(dim=1)).mean()), 3), floor=round(float((f.norm(dim=1) / S["none"][:, p, j].norm(dim=1)).mean()), 3), same_family_same_outcome=m(fam & out), same_family_other_outcome=m(fam & ~out), other_family_same_outcome=m(~fam & out), other_family_other_outcome=m(~fam & ~out), effective_rank=round(float(torch.exp(-(q * q.clamp(min=1e-12).log()).sum())), 1), common_wish=part(d), common_feeling=part(d * sign), held_out_wish=round(float(np.mean([h[0] for h in H])), 2), held_out_feeling=round(float(np.mean([h[1] for h in H])), 2)); print(f"{pn:22s} L{l}", r, flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/geometry.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
