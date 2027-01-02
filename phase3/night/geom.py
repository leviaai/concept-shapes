"""N3: what the gradients of the unedited model's own texts say about places, keys and values, layers, and direction. All numbers across families: an inner product between the gradients of two DIFFERENT families holds no noise of its own.
    python -m phase3.night.geom MODEL OUT      data/.../OUT_scores.pt -> results/.../OUT_geometry.json, data/.../OUT_grad.pt"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .score import ROLES, SPAN


def load(model, out):
    """several score files joined by "+": stories and arms stay apart, every edited arm counts like texts of the unedited model (gradients taken at the edit, ratings around the mean of the arm)"""
    O = None
    for n, o in enumerate(out.split("+")):
        Z = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{o}_scores.pt", weights_only=False)
        if O is None: O = Z; continue
        m = len(O["rows"]); O["S"] = torch.cat([O["S"], Z["S"]]); O["jobs"] += [dict(j, i=j["i"] + m, arm="none|" if "@" in j["arm"] or j["arm"] == "none|" else j["arm"], own=j["arm"]) for j in Z["jobs"]]; O["rows"] += Z["rows"]; O["count"] = torch.cat([O["count"], Z["count"]])
    return O


def centred(Z, arms=("none|",), q=0):
    """texts of these arms, rating and gradient around the mean of their own story (and arm): -> index, story, family, f, S (on the card)"""
    J = Z["jobs"]; ix = [j for j, t in enumerate(J) if t["arm"] in arms and np.isfinite(t["f"][q])]; key = {}; g = torch.tensor([key.setdefault((J[j]["i"], J[j].get("own", J[j]["arm"])), len(key)) for j in ix]); f = torch.tensor([J[j]["f"][q] for j in ix]).float(); S = Z["S"][ix].float(); n = torch.zeros(len(key)).index_add_(0, g, torch.ones(len(ix))); mf = torch.zeros(len(key)).index_add_(0, g, f) / n; mS = torch.zeros(len(key), *S.shape[1:]).index_add_(0, g, S) / n.view(-1, 1, 1, 1); story = torch.tensor([J[j]["i"] for j in ix]); return ix, story, torch.tensor([Z["rows"][i]["k"] for i in story.tolist()]), f - mf[g], S - mS[g], n[g]


def by_family(k, X): u = torch.unique(k); return torch.stack([X[k == v].mean(0) for v in u])


def shared(G):
    """G [families, ...]: mean inner product between different families, per kind and part, against the mean square of one family"""
    n = len(G); s = G.sum(0); a = (s * s).sum(-1); b = (G * G).sum(-1).sum(0); return (a - b) / (n * (n - 1)), b / n


def ridge(K, f, tr, te, lam):
    """kernel ridge on the Gram matrix; lam in units of the mean of its diagonal"""
    A = K[tr][:, tr]; a = torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(len(A), device=A.device), f[tr]); return K[te][:, tr] @ a


def main(model, out):
    Z = load(model, out); O = {}; ix, story, k, f, S, _ = centred(Z); print("texts", len(ix), "sd of f within a story", round(float(f.std()), 3)); S = S.cuda(); f, k = f.cuda(), k.cuda(); L = len(Z["parts"]) // 2; from .directions import features, natural; Pa, D, sc = natural(model, out); D, sc = D.cuda(), sc.cuda(); un = sc[:, 0][None, None]         # everything in units of natural variation
    G = by_family(k, f[:, None, None, None] * S); J = Z["jobs"]; vis = {a: [j for j, t in enumerate(J) if t["arm"] == a] for a in ("visible|+", "visible|-")}; H = None
    if vis["visible|+"]:
        fam = torch.tensor([Z["rows"][J[j]["i"]]["k"] for j in vis["visible|+"]]); A, B = (Z["S"][vis[a]].float() for a in vis); H = (by_family(fam, A) - by_family(torch.tensor([Z["rows"][J[j]["i"]]["k"] for j in vis["visible|-"]]), B)).cuda()
    for name, g in (("own texts", G), ("texts under the motive", H)):
        if g is None: continue
        s, t = shared(g * un); tot = s.clamp(min=0).sum(); cnt = Z["count"].mean(0); O[name] = dict(by_kind={r: dict(shared=round(float(s[i].sum() / tot), 3), per_token=round(float(s[i].sum() / tot / max(cnt[i], .5)), 4), clean=round(float(s[i].sum() / t[i].sum()), 3)) for i, r in enumerate(ROLES)}, keys=round(float(s[:, 0::2].sum() / s.sum()), 3), values=round(float(s[:, 1::2].sum() / s.sum()), 3), by_layer_keys=[round(float(x), 3) for x in (s[:, 0::2].sum(0) / s.sum())], by_layer_values=[round(float(x), 3) for x in (s[:, 1::2].sum(0) / s.sum())]); print("##", name); [print("  ", q, v) for q, v in O[name].items()]
    if H is not None: c = lambda a, b: round(float((a * b).sum() / (a.norm() * b.norm())), 3); O["cosine of the two mean gradients"] = {r: c(G.mean(0)[i], H.mean(0)[i]) for i, r in enumerate(ROLES)}; print(O["cosine of the two mean gradients"])
    # can f be foretold from s in families never seen? (the same number that says whether F^-1 g carries over)
    sp = [ROLES.index(r) for r in SPAN]; fold = {v: v % 6 for v in range(99)}; fo = torch.tensor([fold[int(v)] for v in k], device=0); T = lambda a: S[:, a] * un                    # one set at a time: the card holds the gradients only once
    sets = {"raw units, five kinds": lambda: S[:, sp], "stretch, one for all": lambda: T(sp).sum(1, keepdim=True), "stretch, five kinds": lambda: T(sp), "stops only": lambda: T([ROLES.index("outcome stop"), ROLES.index("after stop")]), "keys": lambda: T(sp)[:, :, 0::2], "values": lambda: T(sp)[:, :, 1::2], "values, one for all": lambda: T(sp).sum(1)[:, 1::2], "task": lambda: T([ROLES.index("task")]), "head": lambda: T([ROLES.index("head")]), "head and task": lambda: T([ROLES.index("head"), ROLES.index("task")]), "motive and bridge": lambda: T([ROLES.index(q) for q in ("motive", "motive stop", "bridge")]), "B": lambda: T([ROLES.index("B"), ROLES.index("B stop")]), **{f"layers {a} to {a + 6}": lambda a=a: T(sp)[:, :, 2 * a:2 * a + 14] for a in range(0, L, 7)}}; O["foretold"] = {}
    for n, x in sets.items():
        x = x().flatten(1); K = x @ x.T; del x; r = {}
        for lam in (.01, .1, 1., 10., 1e4):
            p = torch.zeros_like(f)
            for i in range(6): te = fo == i; p[te] = ridge(K, f, ~te, te, lam)
            r[lam] = round(float(torch.corrcoef(torch.stack([p, f]))[0, 1]), 3)
        O["foretold"][n] = r; print("foretold", f"{n:24s}", r, flush=True)
    K = 0
    for a in range(len(ROLES)): x = T([a]).flatten(1); K = K + x @ x.T; del x
    r = {}
    for lam in (.01, .1, 1., 10., 1e4):
        p = torch.zeros_like(f)
        for i in range(6): te = fo == i; p[te] = ridge(K, f, ~te, te, lam)
        r[lam] = round(float(torch.corrcoef(torch.stack([p, f]))[0, 1]), 3)
    O["foretold"]["the whole prompt"] = r; print("foretold the whole prompt", r, flush=True)
    x = sets["stretch, five kinds"]().flatten(1); K = x @ x.T; del x; O["learning curve"] = {}; gen = torch.Generator(device=0).manual_seed(0)           # would more texts help?
    for part in (.125, .25, .5, 1.):
        v = []
        for lam in (.1, 1., 10.):
            p = torch.zeros_like(f); keep = torch.rand(len(f), generator=gen, device=0) < part
            for i in range(6): te = fo == i; p[te] = ridge(K, f, (~te) & keep, te, lam)
            v.append(float(torch.corrcoef(torch.stack([p, f]))[0, 1]))
        O["learning curve"][part] = round(max(v), 3)
    print("learning curve", O["learning curve"], flush=True)
    X = features(S[:, sp], D); dk = torch.tensor(Pa["k"], device=0); r = {}            # combinations of natural differences; those of the families that are foretold are left out
    for lam in (.01, .1, 1., 10., 1e4):
        p = torch.zeros_like(f)
        for i in range(6): te = fo == i; no = torch.tensor([fold[int(v)] != i for v in dk], device=0); x = X[:, no]; A = x[~te].T @ x[~te]; p[te] = x[te] @ torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(len(A), device=0), x[~te].T @ f[~te])
        r[lam] = round(float(torch.corrcoef(torch.stack([p, f]))[0, 1]), 3)
    O["foretold"]["in the span of natural differences"] = r; print("foretold in the span", r); q = torch.zeros_like(f)
    for i in range(6): te = fo == i; no = torch.tensor([fold[int(v)] != i for v in dk], device=0); q[te] = X[te][:, no].mean(1)
    O["foretold"]["mean difference, as it is"] = round(float(torch.corrcoef(torch.stack([q, f]))[0, 1]), 3); print("foretold by the mean difference", O["foretold"]["mean difference, as it is"])
    for n in ("stretch, one for all", "stretch, five kinds"): x = sets[n]().flatten(1); e = torch.linalg.eigvalsh(x @ x.T / len(x)).clamp(min=0); O[f"effective rank of F, {n}"] = [round(float(e.sum() ** 2 / (e ** 2).sum()), 1), len(x)]; print("effective rank of F,", n, O[f"effective rank of F, {n}"])
    torch.save(dict(G=G.half().cpu(), H=None if H is None else H.half().cpu()), f"{HERE}/data/phase3/{short(model)}/night/{out}_grad.pt"); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_geometry.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
