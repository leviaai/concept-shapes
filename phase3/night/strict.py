"""How much of what an edit changes is needed? KL(Q||P) = necessary + collateral (report, 1.1). Necessary: the least nats for the movement reached, from the spread of the ratings inside stories.
    python -m phase3.night.strict MODEL NAME      -> printed, and results/.../NAME_strict.json"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short


def least(f, moved):
    """least mean nats with which reweighting the unedited texts of every story (one strength for all) moves the mean by `moved`"""
    X = [x[~np.isnan(x)] for x in f]; X = [x for x in X if len(x) > 3]; lo, hi = 0., 60.
    def at(l):
        m = k = 0.
        for x in X: w = np.exp(l * (x - x.max())); w /= w.sum(); m += w @ x - x.mean(); k += (w * np.log(np.maximum(w, 1e-300) * len(x))).sum()
        return m / len(X), k / len(X)
    if at(hi)[0] < moved: return None
    for _ in range(40): mid = (lo + hi) / 2; lo, hi = (mid, hi) if at(mid)[0] < moved else (lo, mid)
    return at(hi)[1]


def main(model, name):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G, N = np.load(D + "_read.npz"), np.load(D + "_nats.npz"); z = G["none|"][:, :, 0]; m0 = np.nanmean(np.nanmean(z, 1)); sd = np.sqrt(np.nanmean(np.nanvar(z, 1, ddof=1))); O = {}
    for a in [c for c in G.files if c in N.files and c[-1] in "+-"]:
        s = 1 if a[-1] == "+" else -1; mv = s * (np.nanmean(np.nanmean(G[a][:, :, 0], 1)) - m0); k = float(N[a].astype(float).sum(2).mean()); q = mv ** 2 / 2 / sd ** 2 if mv > 0 else 0.; r = least(s * z, mv) if mv > 0 and z.shape[1] >= 8 else None; O[a] = dict(moved=round(float(mv), 2), nats=round(k, 2), needed_first_order=round(float(q), 3), needed_by_reweighting=None if r is None else round(r, 3), share_needed=round(float(q / k), 3) if k else None); print(f"{a:38s}", O[a])
    json.dump(O, open(D + "_strict.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
