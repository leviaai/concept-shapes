"""N13. Does a change that depends on the context beat one for all? The regression of the rating on the gradients with a product kernel:  K(text, text') (1 + c k(context, context')).  c = 0: one edit for every story. c > 0: the edit of a story is  D_c = sum_n a_n s_n (1 + c k(c_n, c)),  a mixture of local edits weighed by likeness of contexts, with nothing to train but the ridge.
Likeness is read from the clean memory of the same tokens (or from the event happening or not). Families that are foretold are never in the fit. No text is written here.
    python -m phase3.night.local MODEL OUT [CONFIG]      -> results/.../OUT_local.json, data/.../OUT_contexts.pt"""
import json, os, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .directions import natural, stretch
from .geom import centred, load, ridge
from .score import ROLES, SPAN


def contexts(b, R, size=48):
    """clean entries of every story, mean over each kind of token: [stories, parts, kinds, width]"""
    from .engine import Prompts
    O = []
    for at in range(0, len(R), size): r = R[at:at + size]; P = Prompts(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); W = W / W.sum(1, keepdim=True).clamp(min=1); K = P.record(); O.append(torch.stack([torch.einsum("ncr,ncd->nrd", W[:, :-1], K[p].float()) for p in b.parts], 1).half().cpu())
    return torch.cat(O)


def likeness(Z, sc):
    """cosine between contexts around their mean, every part in units of natural variation"""
    z = (Z.float() / sc).flatten(1); z = z - z.mean(0); z = z / z.norm(dim=1, keepdim=True); return z @ z.T


def main(model, out, conf="n3p"):
    from . import configs
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}_contexts.pt"; _, _, sc = natural(model, out)
    if not os.path.exists(F): from .engine import Model; b = Model(model); torch.save(contexts(b, getattr(configs, conf)(b)["rows"]), F); del b; torch.cuda.empty_cache()
    C = torch.load(F); Z = load(model, out); R = Z["rows"]; ix, story, k, f, S, _ = centred(Z); S = S[:, [ROLES.index(r) for r in SPAN]].cuda() * sc.cuda()[:, 0][None, None]; x = S.flatten(1); K = x @ x.T; f, story, k = f.cuda(), story.cuda(), k.cuda(); lk = likeness(C, sc).cuda(); well = torch.tensor([r["well"] for r in R], device=0).float(); W = (well[:, None] == well[None]).float() * 2 - 1; vals = [p for p in range(C.shape[1]) if p % 2]; kinds = {"happens or not": W, "likeness": lk, "likeness, sharper": torch.exp((lk - 1) / .3), "likeness, values of layers 10 to 20": likeness(C[:, 21:42:2], sc[21:42:2]).cuda()}; O = {}; fo = k % 6
    def held(K):
        r = {}
        for lam in (.1, 1., 10.):
            p = torch.zeros_like(f)
            for i in range(6): te = fo == i; p[te] = ridge(K, f, ~te, te, lam)
            r[lam] = round(float(torch.corrcoef(torch.stack([p, f]))[0, 1]), 3)
        return r
    O["one for all"] = held(K); print("one for all", O["one for all"], flush=True)
    for n, M in kinds.items():
        m = M[story][:, story]
        for c in (.5, 1., 3., None): O[f"{n}, c {c}"] = held(K * (m if c is None else 1 + c * m)); print(f"{n:40s} c {c}", O[f"{n}, c {c}"], flush=True)
    own = (story[:, None] == story[None]).float(); g = (K * (f[:, None] * f[None])); fam = (k[:, None] == k[None]).float(); d = torch.eye(len(f), device=0); m = lambda M: float((g * M).sum() / M.sum()); O["<g, g'> of two texts"] = dict(same_story=m(own - d), same_family=m(fam - own), other_family=m(1 - fam), other_family_same_outcome=m((1 - fam) * (W[story][:, story] > 0)), other_family_other_outcome=m((1 - fam) * (W[story][:, story] < 0))); print("inner products of rated gradients", {a: round(v, 4) for a, v in O["<g, g'> of two texts"].items()})
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_local.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
