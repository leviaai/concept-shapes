"""The ideal edit of the night, Q* ~ P exp(lambda f), made from unedited texts by reweighting: what does IT do to the facts when the asked feeling clashes with the event? And the same with the told event held fixed (Q(C) = P(C)).
    python -m phase4.floor MODEL NAME[,NAME]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot


def tilt(f, lam, C=None):
    """weights of the texts of one story; C: what is held fixed (the chance of every value of C stays as it was)"""
    w = np.exp(lam * (f - f.mean())); w /= w.sum()
    if C is None: return w
    for c in np.unique(C): i = C == c; w[i] *= i.mean() / w[i].sum()
    return w


def main(model, names):
    T = []
    for n in names.split(","):
        G = np.load(f"{HERE}/results/phase3/{short(model)}/night/{n}_read.npz")["none|"]; R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{n}.json"))["rows"]
        T += [(r["k"], r["well"], g[~np.isnan(g[:, 0])][:, [0, 2]]) for r, g in zip(R, G)]
    T = [t for t in T if len(t[2]) >= 4]; e = np.array([t[0] for t in T]); print(names, len(T), "stories,", len(T[0][2]), "texts each"); O = {}
    for hold in (False, True):
        for lam in (.5, 1., 2., 4.):
            V = []
            for k, well, g in T:
                v = []
                for s in (1, -1): w = tilt(g[:, 0], lam * s, g[:, 1] if hold else None); u = 1 / len(g); v.append((s * ((w - u) * g[:, 0]).sum(), ((w - u) * (g[:, 1] == 0)).sum(), (w * np.log(w / u + 1e-30)).sum()))
                V.append(v if well else v[::-1])                # first: fits, second: clashes
            V = np.array(V); o = O[f"{'event held' if hold else 'free'} {lam}"] = {c: dict(moved=boot(lambda i: V[i, j, 0].mean(), e)[:3], facts=boot(lambda i: 100 * V[i, j, 1].mean(), e)[:3], nats=round(float(V[:, j, 2].mean()), 2)) for j, c in enumerate(("fits", "clash"))}; print(f"{'event held' if hold else 'free':10s} lambda {lam}", o)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/floor_{names.replace(',', '_')}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
