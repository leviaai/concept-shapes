"""How good could an edit made for ONE story be? Each text is foretold from the other texts of its own story (slopes at A's stretch), alone and together with what all other families teach. A lower bound: 15 texts are few. Processor only.
    python -m phase3.night.instory MODEL OUT"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .directions import natural
from .geom import centred, load
from .score import SPAN


def main(model, out):
    torch.set_num_threads(64); Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]]; _, _, sc = natural(model, out); O = {}
    for what, cut in (("all entries", slice(None)), ("values", slice(1, None, 2))):
        ix, st, k, f, S, _ = centred(dict(Z, S=Z["S"][:, :, cut])); x = (S * sc[cut, 0][None, None]).flatten(1); K = (x @ x.T).double(); K = K / K.diagonal().mean(); f = f.double(); del S, x; g = torch.zeros_like(f); c = lambda a: round(float(torch.corrcoef(torch.stack([a, f]))[0, 1]), 3); A = K * 1.0
        for i in range(6): te = k % 6 == i; g[te] = K[te][:, ~te] @ torch.linalg.solve(K[~te][:, ~te] + 1. * torch.eye(int((~te).sum()), dtype=K.dtype), f[~te])
        r = {}
        for lam in (.3, 1., 3., 10.):
            p = torch.zeros_like(f)
            for s in torch.unique(st):
                i = torch.nonzero(st == s)[:, 0]
                if len(i) < 6: continue
                for a in range(len(i)):                           # leave one text out; the others are centred without it
                    o = torch.cat([i[:a], i[a + 1:]]); y = f[o] - f[o].mean(); kk = K[i[a]][o] - K[o][:, o].mean(0); Ko = K[o][:, o]; Ko = Ko - Ko.mean(0) - Ko.mean(1)[:, None] + Ko.mean(); p[i[a]] = (kk - kk.mean()) @ torch.linalg.solve(Ko + lam * torch.eye(len(o), dtype=K.dtype), y)
            r[lam] = (c(p), p)
        b = max(r, key=lambda q: r[q][0]); mix = max((c(g / g.std() + w * r[b][1] / r[b][1].std()), w) for w in (0., .3, .6, 1., 2.)); O[what] = dict(from_other_families=c(g), from_its_own_story={q: v[0] for q, v in r.items()}, both=mix[0], weight=mix[1]); print(what, O[what], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_instory.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
