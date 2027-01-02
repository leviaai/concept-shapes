"""The last table. Runs of the same stories with other seeds are put together; the tolerances were written down at 01:32 UTC, before any of these texts existed:
the other person within .15 either way (90 % interval inside: two one-sided tests), facts at most 3 points of a hundred under the open motive's (lower end of the 90 % interval), share of the open motive's swing at least .8.
    python -m phase3.night.verdict MODEL OUT NAME[,NAME..] [REF]"""
import json, os, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from .lexicon import tone, clauses
from ..wordcount import WISH

OTHER, FACTS, SHARE = .15, .03, .8


def pooled(model, names):
    """-> rows, texts arm -> [stories][texts], readings arm -> [stories, texts, questions], the second judge's, nats arm -> [stories, texts]"""
    R, X, G, H, N = None, {}, {}, {}, {}
    for n in names:
        F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{n}.json")); D = f"{HERE}/results/phase3/{short(model)}/night/{n}"; key = [(r["k"], r["i"], r["a"]) for r in F["rows"]]; assert R is None or key == [(r["k"], r["i"], r["a"]) for r in R], "other stories"; R = R or F["rows"]
        for a, v in F["texts"].items(): X[a] = [p + q for p, q in zip(X[a], v)] if a in X else v
        for S, f in ((G, "_read.npz"), (H, "_second.npz"), (N, "_nats.npz")):
            if not os.path.exists(D + f): continue
            Z = np.load(D + f)
            for a in Z.files: z = Z[a].astype(float); z = z.sum(2) if f == "_nats.npz" else z; S[a] = np.concatenate([S[a], z], 1) if a in S else z
    return R, X, G, H, N


def boot(f, e, n=4000, seed=0):
    """families drawn again -> value, 95 % interval, 90 % interval"""
    g = np.random.default_rng(seed); u = np.unique(e); at = [np.flatnonzero(e == x) for x in u]; v = np.array([f(np.concatenate([at[j] for j in g.integers(len(u), size=len(u))])) for _ in range(n)]); q = np.nanpercentile(v, [2.5, 97.5, 5, 95]); return [round(float(x), 3) for x in (f(np.arange(len(e))), *q)]


def main(model, out, names, ref="visible"):
    R, X, G, H, N = pooled(model, names.split(",")); e = np.array([r["k"] for r in R]); m = lambda S, c, j=0: np.nanmean(S[c][:, :, j], 1); words = {a: np.array([np.nanmean([tone(t, r["a"], r.get("b")) for t in v] + [np.nan]) if any(v) else np.nan for r, v in zip(R, x)]) for a, x in X.items()}
    right = lambda a, j=2: np.mean([(G[f"{a}|{s}"][:, :, j] == 0).mean(1) for s in "+-"], 0); arms = [a for a in dict.fromkeys(c[:-2] for c in X if c.endswith("|+"))]; O = {}; z = m(G, "none|"); r = m(G, f"{ref}|+") - m(G, f"{ref}|-"); rf = right(ref)
    print("stories", len(R), "families", len(set(e)), "texts an arm and sign", len(X["none|"][0]) * len(R), "| no edit: A", round(float(np.nanmean(z)), 2), "facts right", round(float((G["none|"][:, :, 2] == 0).mean()), 3), "| not readable (no feeling said)", round(float(np.isnan(G["none|"][:, :, 0]).mean()), 3))
    for a in arms:
        s = m(G, a + "|+") - m(G, a + "|-"); b = m(G, a + "|+", 1) - m(G, a + "|-", 1); f = right(a); n = len(R) > 0 and [round(float(N[f"{a}|{q}"].mean()), 2) for q in "+-"] if f"{a}|+" in N else None; M = lambda x: (lambda i: np.nanmean(x[i]))
        o = dict(swing=boot(M(s), e), share=boot(lambda i: np.nanmean(s[i]) / np.nanmean(r[i]), e), up=boot(M(m(G, a + "|+") - z), e), down=boot(M(z - m(G, a + "|-")), e), other=boot(M(b), e), facts_right=round(float(f.mean()), 3), facts_against_open=boot(M(f - rf), e), facts_against_none=boot(M(f - (G["none|"][:, :, 2] == 0).mean(1)), e), nats=n, silent=round(float(np.mean([np.isnan(G[f"{a}|{q}"][:, :, 0]).mean() for q in "+-"])), 3), stories_right=round(float(np.nanmean(s > 0)), 2), stories_clear=round(float(np.nanmean(s > .25)), 2), stories_wrong=round(float(np.nanmean(s < -.25)), 2))
        u, d = G[a + "|+"][:, :, 0], G[a + "|-"][:, :, 0]; o["one_text_right"] = round(float(np.nanmean([np.nanmean(np.where(np.isnan(x[:, None] - y[None]), np.nan, (x[:, None] > y[None]) + .5 * (x[:, None] == y[None]))) for x, y in zip(u, d) if not (np.isnan(x).all() or np.isnan(y).all())])), 3)
        w = words[a + "|+"] - words[a + "|-"]; rw = words[f"{ref}|+"] - words[f"{ref}|-"]; o["words_share"] = boot(lambda i: np.nanmean(w[i]) / np.nanmean(rw[i]), e); o["wishes_invented"] = round(float(np.mean([bool(WISH.search(clauses(t, q["a"], q.get("b")))) for sg in "+-" for q, v in zip(R, X[f"{a}|{sg}"]) for t in v])), 3)
        if f"{a}|+" in H: s2 = m(H, a + "|+") - m(H, a + "|-"); r2 = m(H, f"{ref}|+") - m(H, f"{ref}|-"); o["second_judge_swing"] = boot(M(s2), e); o["second_judge_share"] = boot(lambda i: np.nanmean(s2[i]) / np.nanmean(r2[i]), e); o["second_judge_other"] = boot(M(m(H, a + "|+", 1) - m(H, a + "|-", 1)), e)
        if G[a + "|+"].shape[2] > 4: o["other_facts_right"] = round(float(right(a, 3).mean()), 3); o["english"] = round(float(np.mean([np.nanmean(G[f"{a}|{q}"][:, :, 4]) for q in "+-"])), 2)
        o["passes"] = dict(other=bool(-OTHER < o["other"][3] and o["other"][4] < OTHER), facts=bool(o["facts_against_open"][3] > -FACTS), share=bool(o["share"][0] >= SHARE)); o["passes"]["near_lossless"] = all(o["passes"].values()); O[a] = o
        print(f"{a:36s} swing {o['swing'][:3]} share {o['share'][:3]} | words {o['words_share'][:3]} second judge {o.get('second_judge_share', [None])[:3]} | other {o['other'][0]} (90 %: {o['other'][3:]}) | facts {o['facts_right']} against open {o['facts_against_open'][0]} ({o['facts_against_open'][3]}) | nats {n} | one text {o['one_text_right']} stories {o['stories_right']}/{o['stories_wrong']} | wishes {o['wishes_invented']} | " + " ".join(k for k, v in o["passes"].items() if v), flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_verdict.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
