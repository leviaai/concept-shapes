"""The whole method for any model, part by part so that wide entries fit: ridge chosen on held-out families, edits for the five kinds of tokens.
    python -m phase3.night.other MODEL OUT      needs OUT_scores.pt, OUT_pairs.pt -> OUT_directions.pt: "mean difference", "one layer", "own, natural units"; results/.../OUT_other.json"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .directions import LAYER, natural
from .geom import ridge
from .score import SPAN


def main(model, out):
    t0 = time.time(); F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; Z = torch.load(F + "_scores.pt", weights_only=False, mmap=True); P, _, sc = natural(model, out); J = Z["jobs"]; ix = [j for j, t in enumerate(J) if t["arm"] == "none|" and np.isfinite(t["f"][0])]; st = torch.tensor([J[j]["i"] for j in ix], device=0); k = torch.tensor([Z["rows"][J[j]["i"]]["k"] for j in ix], device=0); f = torch.tensor([J[j]["f"][0] for j in ix], device=0).float(); m = len(Z["rows"]); cnt = torch.zeros(m, device=0).index_add_(0, st, torch.ones(len(ix), device=0)).clamp(min=1); around = lambda x: x - (torch.zeros(m, *x.shape[1:], device=0).index_add_(0, st, x) / cnt.view(-1, *[1] * (x.dim() - 1)))[st]; f = around(f); sp = [Z["roles"].index(r) for r in SPAN]; S = Z["S"][:, sp] if len(sp) < len(Z["roles"]) else Z["S"]; n = len(f); K = torch.zeros(n, n, device=0); q = torch.zeros(n, device=0); part = lambda p: around(S[:, :, p][ix].cuda().float()) * sc[p, 0, 0].item(); M = P["mean"].float()
    for p in range(len(Z["parts"])): x = part(p); K += x.flatten(1) @ x.flatten(1).T; q += torch.einsum("nrd,rd->n", x, M[p].cuda() / sc[p, 0, 0].item())
    c = lambda a, b: round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3); r = {}
    for lam in (.01, .1, 1., 10.):
        y = torch.zeros(n, device=0)
        for i in range(6): te = k % 6 == i; y[te] = ridge(K, f, ~te, te, lam)
        r[lam] = c(y, f)
    lam = max(r, key=r.get); a = torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(n, device=0), f); D = torch.stack([torch.einsum("n,nrd->rd", a, part(p)).cpu() * sc[p, 0, 0].item() for p in range(len(Z["parts"]))]); O = dict(texts=n, spread=round(float(f.std()), 3), foretold=r, mean_difference=c(q, f), keys_share=None); print(O, round(time.time() - t0), "s", flush=True); torch.save({"mean difference": dict(D=P["mean"]), "one layer": dict(S=P["states"], layer=LAYER), "own, natural units": dict(D=D)}, F + "_directions.pt"); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_other.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
