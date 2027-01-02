"""One table for every run of phase 4: movement and facts apart for feelings that fit the event (good/+, bad/-) and that clash with it, both signs, the other person, single stories, nats. Intervals: families drawn again.
    python -m phase4.table MODEL NAME[,NAME..]       runs of the same stories are laid side by side"""
import json, os, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot


def read(model, names, tag="read"):
    G, N, X, R = {}, {}, {}, None
    for n in names:
        F = json.load(open(f"{HERE}/data/phase4/{short(model)}/{n}.json")); key = [(r["k"], r["a"], r["well"]) for r in F["rows"]]; assert R is None or key == [(r["k"], r["a"], r["well"]) for r in R], "other stories"; R = R or F["rows"]; D = f"{HERE}/results/phase4/{short(model)}/{n}"
        for S, f in ((G, f"_{tag}.npz"), (N, "_nats.npz")):
            if os.path.exists(D + f): Z = np.load(D + f); [S.setdefault(a, Z[a].astype(float)) for a in Z.files]
        [X.setdefault(a, v) for a, v in F["texts"].items()]
    w = np.array([bool(r["well"]) for r in R])                               # arms written cell by cell: back to + and -
    for S in (G, N):
        for a in {c.rpartition("|")[0] for c in S if c.endswith(("|clash", "|fits"))}:
            x = next(S[a + c] for c in ("|clash", "|fits") if a + c in S); f, c = (S.get(a + q, np.full_like(x, np.nan)) for q in ("|fits", "|clash")); i = w.reshape(-1, *[1] * (x.ndim - 1)); S[a + "|+"], S[a + "|-"] = np.where(i, f, c), np.where(i, c, f)
    return R, G, N, X


def measures(R, G, N, a):
    """-> {name: a number for every story}; c: + sign first"""
    well = np.array([bool(r["well"]) for r in R]); z = G["none|"]; m = lambda g, j: np.nanmean(g[:, :, j], 1); p, q = G[a + "|+"], G[a + "|-"]; up, down = m(p, 0) - m(z, 0), m(z, 0) - m(q, 0); share = lambda g, v: np.where(np.isnan(g[:, :, 2]), np.nan, g[:, :, 2] == v).mean(1); pick = lambda x, y: (np.where(well, x, y), np.where(well, y, x)); O = dict(swing=up + down, up=up, down=down)
    O["move fits"], O["move clash"] = pick(up, down)
    for v, n in ((0, "right"), (1, "wrong"), (2, "left out")): O[f"{n} fits"], O[f"{n} clash"] = (100 * x for x in pick(share(p, v) - share(z, v), share(q, v) - share(z, v)))
    O["facts"] = (O["right fits"] + O["right clash"]) / 2; O["other"] = m(p, 1) - m(q, 1); O["other fits"], O["other clash"] = pick(m(p, 1) - m(z, 1), m(z, 1) - m(q, 1))
    if min(z.shape[2], p.shape[2], q.shape[2]) > 4: O["other facts"] = 50 * ((p[:, :, 3] == 0).mean(1) + (q[:, :, 3] == 0).mean(1) - 2 * (z[:, :, 3] == 0).mean(1)); O["english"] = (m(p, 4) + m(q, 4)) / 2 - m(z, 4)
    if a + "|+" in N: O["nats fits"], O["nats clash"] = pick(N[a + "|+"].sum(2).mean(1), N[a + "|-"].sum(2).mean(1))
    return O


def main(model, names, tag="read"):
    R, G, N, X = read(model, names.split(","), tag); e = np.array([r["k"] for r in R]); z = G["none|"]; W = {}; print(f"{len(R)} stories, {len(set(e))} families, {z.shape[1]} texts an arm and sign | unedited: feeling {np.nanmean(z[:, :, 0]):.2f}, facts right {(z[:, :, 2] == 0).mean():.3f} wrong {(z[:, :, 2] == 1).mean():.3f}; good event {np.mean([(g[:, 2] == 0).mean() for g, r in zip(z, R) if r['well']]):.3f}, bad {np.mean([(g[:, 2] == 0).mean() for g, r in zip(z, R) if not r['well']]):.3f}"); ci = lambda v, d=2: (lambda b: f"{b[0]:.{d}f} [{b[1]:.{d}f}, {b[2]:.{d}f}]")(boot(lambda i: np.nanmean(v[i]), e, 1000))
    print("| arm | swing | move fits | move clash | facts fits | facts CLASH | wrong clash | points lost a point moved | other person, clash | stories right / wrong way | nats fits / clash |\n|" + "---|" * 11)
    for a in dict.fromkeys(c[:-2] for c in G if c.endswith("|+")):
        m = measures(R, G, N, a); g = lambda k: float(np.nanmean(m[k])); cl = g("move clash"); W[a] = {k: boot(lambda i: np.nanmean(v[i]), e, 1000)[:3] for k, v in m.items()}; s = m["swing"] if np.isfinite(m["swing"]).any() else m["move clash"]; half = 1 if s is m["swing"] else .5; ok = s[np.isfinite(s)]; W[a]["stories right"], W[a]["stories wrong"] = round(float((ok > .25 * half).mean()), 3), round(float((ok < -.25 * half).mean()), 3)
        print(f"| {a} | {ci(s)} | {g('move fits'):.2f} | {ci(m['move clash'])} | {ci(m['right fits'], 1)} | {ci(m['right clash'], 1)} | {g('wrong clash'):.1f} | {-g('right clash') / cl if cl > .1 else float('nan'):.1f} | {ci(m['other clash'])} | {W[a]['stories right']:.2f} / {W[a]['stories wrong']:.2f} | " + (f"{g('nats fits'):.1f} / {g('nats clash'):.1f}" if "nats fits" in m else "-") + " |", flush=True)
    json.dump(W, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_table{'' if tag == 'read' else '_' + tag}.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
