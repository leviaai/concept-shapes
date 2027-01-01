"""Detector, degree reader and vector of one concept, fitted from the repository's rated sentences (texts/*.jsonl, their `fit` settings only) and, for the second reader, from rated answers of the `fit` split. Nothing here sees calibration, development or final texts."""
import numpy as np, torch
from shapes.idea import EVERY, LAMS, TEACH, Sentences, cv, folds, ridge, run, teach
from shapes.quality import wiki
from .write import BINS

DEPTH = (.11, .25, .4, .54, .68, .82)          # 7B: blocks 3 7 11 15 19 23


def layers_of(lab): return sorted({round(len(lab.L) * d) for d in DEPTH})


def prefixes(t, at=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 40, 60, 90, 130)):
    """t [len, width] token states -> running means at some lengths, always with the full one"""
    c = t.cuda().float().cumsum(0); n = [a for a in at if a < len(t)] + [len(t)]; return c[torch.tensor(n, device=0) - 1] / torch.tensor(n, device=0)[:, None], torch.tensor(n, device=0)


def fit_concept(lab, c, L):
    """-> {layer: dict(D, norm, resid, score, limit, limits, reader, ...)} and what is known about the detector at every prefix length"""
    W = [t[:32] for t in wiki(lab.tok, 300, 200)]; S = Sentences(lab, c, W); M, tok = run(lab, S.X, grab=L, tokens=True); pos = S.at("fit", *EVERY); hi, lo = pos[S.rating[pos] >= 6.5], pos[S.rating[pos] <= 2.5]; O, info = {}, {}
    for i, l in enumerate(L):
        m = M[:, i]; d = m[hi].mean(0) - m[lo].mean(0); lam = max(LAMS, key=lambda v: cv(S, m, TEACH["all"], v)); ix, y, _, g = teach(S, m, TEACH["all"], lam); s = g(torch.ones(len(ix), dtype=torch.bool, device=0)); held = torch.zeros(len(ix), device=0).double(); by = [[] for _ in BINS]; every = [[] for _ in BINS]
        for f in folds(S, ix):
            if not f.any(): continue
            z = g(~f); held[f] = z(m[ix[f]]).double()
            for j, v in zip(ix[f].tolist(), y[f].tolist()):
                P, n = prefixes(tok[j][i]); k = (torch.bucketize(n.float(), torch.tensor(BINS, device=0).float(), right=True) - 1).tolist()
                for a, b in zip(k, z(P).tolist()): (by if v < 0 else every)[a].append(b)
        limit = held[y < 0].quantile(.98).item(); limits = [float(np.quantile(b, .98)) if b else limit for b in by]; info[l] = dict(lam=lam, auc_held=float((held[y > 0][:, None] > held[y < 0]).double().mean()), false_by_length=[float(np.mean(np.array(b) > limit)) for b in by], found_by_length=[float(np.mean(np.array(b) > limit)) for b in every], found_by_length_new=[float(np.mean(np.array(b) > t)) for b, t in zip(every, limits)], resid=m[pos].norm(dim=1).mean().item(), step=d.norm().item())
        P, Y, G = [], [], []; sets = S.setting[pos.cpu().numpy()]; names = sorted(set(sets))
        for j, q in zip(pos.tolist(), sets): p, n = prefixes(tok[j][i], (4, 8, 14)); P.append(p); Y += [S.rating[j].item()] * len(p); G += [names.index(q) % 5] * len(p)
        O[l] = dict(D=d, score=s, limit=limit, limits=limits, P=torch.cat(P), Y=torch.tensor(Y, device=0).double(), G=torch.tensor(G, device=0))
    return O, info


def reader(P, Y, G, w=None, lams=(1e-3, 1e-2, 1e-1, 1.)):
    """ridge to the rating, strength of the penalty by leaving out whole groups -> f(h), not yet cut to 0 to 9, and its error on the groups left out"""
    w = torch.ones(len(Y), device=0).double() if w is None else w; best = None
    for lam in lams:
        e = torch.zeros(len(Y), device=0).double()
        for g in G.unique():
            a = G != g; f = ridge(P[a], Y[a], lam, w[a]); e[~a] = (f(P[~a]).double().clamp(0, 9) - Y[~a]).abs()
        v = float((e * w).sum() / w.sum())
        if best is None or v < best[0]: best = (v, lam)
    f = ridge(P, Y, best[1], w); return f, dict(lam=best[1], held_error=best[0])

