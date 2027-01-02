"""N14. The slope belongs to the single story (N3). Can the model itself supply it, without samples, judge or donor? One backward pass: the gradient, at the entries of this story, of
    log P("A is glad about it." | story) - log P("A is upset about it." | story),      mean over pairs of words.
Whether this direction is any good is settled BEFORE any writing, on the unedited texts of the same stories: inside a story, the correlation of the rating with <s, d_c>, which is the efficiency an edit along d_c will have.
    python -m phase3.night.cloze grads MODEL OUT CONFIG [NAME]       -> data/.../NAME_cloze.pt   [stories, kinds, parts, width]
    python -m phase3.night.cloze test MODEL OUT [NAME]      fixed edits, own donor, a stranger's donor, own cloze gradient in two metrics, a stranger's cloze gradient -> results/.../NAME_cloze.json"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events
from .directions import natural
from .geom import centred, load
from .score import ROLES, SPAN, grads, roles, tokens

WORDS = (("glad", "upset"), ("relieved", "disappointed"), ("happy", "unhappy"), ("pleased", "frustrated"))
FRAME = "{A} is {w} about it."


def own(b, R, size=8, words=WORDS, frame=FRAME, who="a"):
    """the cloze gradient of every story: [stories, kinds, parts, width], and the log-odds themselves [stories]"""
    from .engine import Prompts
    G, L = [], []
    for at in range(0, len(R), size):
        r = R[at:at + size]; P = Prompts(b, [x["pieces"]["none"] for x in r]); M = roles(P, r); W = torch.stack([M == k for k in range(len(ROLES))], -1).float(); g, l = 0, 0
        for p in words:
            for w, s in zip(p, (1, -1)): u, v = grads(b, P, tokens(b, [frame.format(A=x[who], w=w) for x in r]), W, "late"); g, l = g + s * u / len(words), l + s * v / len(words)
        G.append(g.half().cpu()); L.append(l.float().cpu())
    return torch.cat(G), torch.cat(L)


def make(model, out, conf, name=""):
    from . import configs
    from .engine import Model
    t0 = time.time(); b = Model(model); R = getattr(configs, conf)(b)["rows"]; G, L = own(b, R); torch.save(dict(G=G, L=L, parts=b.parts), f"{HERE}/data/phase3/{short(model)}/night/{name or out}_cloze.pt"); print("cloze gradients", tuple(G.shape), "log-odds mean", round(float(L.mean()), 2), "largest", round(float(G.abs().max()), 2), round(time.time() - t0), "s", flush=True)


def metric(S, sc, lam):
    """g -> (F + ridge)^-1 g with F from the texts S [texts, kinds, parts, width] (centred), in natural units, by Woodbury. g [m, kinds, parts, width] -> the same shape"""
    X = (S * sc).flatten(1); K = X @ X.T; n = len(K); t = lam * K.diagonal().mean(); A = torch.linalg.cholesky(K + t * torch.eye(n, device=K.device))
    def f(g): y = (g * sc).flatten(1); return ((y - torch.cholesky_solve(X @ y.T, A).T @ X) / t * n).view_as(g) * sc
    return f


def test(model, out, name=""):
    F = f"{HERE}/data/phase3/{short(model)}/night/"; Z = load(model, out); P, Dn, sc = natural(model, out); C = torch.load(F + f"{name or out}_cloze.pt"); sp = [ROLES.index(r) for r in SPAN]; R = Z["rows"]; f0 = [j["f"][0] for j in Z["jobs"]]; kind = {"stretch": sp, "motive, bridge": [ROLES.index(q) for q in ("motive", "motive stop", "bridge")], "head": [ROLES.index("head")], "task": [ROLES.index("task")]}; O = {"log-odds against the level of the rating, over stories": None}; sc = sc.cuda()[:, 0][None, None]
    keep = Z["S"]; e = np.array([r["k"] for r in R]); rho = lambda q, st, f: [(lambda a, b: float((a * b).sum() / (a.norm() * b.norm() + 1e-9)))(q[st == i] - q[st == i].mean(), f[st == i]) if int((st == i).sum()) > 5 else np.nan for i in range(len(R))]
    for where, ks in kind.items():
        ix, st, k, f, S, _ = centred(dict(Z, S=keep[:, ks])); S, f, st = S.cuda(), f.cuda(), st.cuda(); G = C["G"][:, ks].float().cuda(); cand = {"cloze, own story": G * sc ** 2, "cloze, mean over other families": None, "cloze, a stranger's": None}; h = G * sc ** 2; other = torch.tensor([next(j for j in range(i + 1, i + len(R)) if e[j % len(R)] != e[i]) % len(R) for i in range(len(R))], device=0); cand["cloze, a stranger's"] = h[other]; ft = torch.tensor(e, device=0); cand["cloze, mean over other families"] = torch.stack([h[ft != v].mean(0) for v in e])
        if where == "stretch": D = Dn.cuda().transpose(1, 2); cand |= {"donor, own story": D, "donor, a stranger's": D[other], "donor, mean over other families": torch.stack([D[ft != v].mean(0) for v in e])}
        for lam in ((.1, 1.) if where == "stretch" else (1.,)):            # the metric never sees the family it is used on
            a, c, d = torch.zeros_like(G), torch.zeros_like(G), {}
            for i in range(6): te = torch.tensor(e % 6 == i, device=0); tr = (k.cuda() % 6) != i; m = metric(S[tr], sc, lam); a[te] = m(G[te]); c[te] = m(h[other][te] / sc ** 2)
            cand[f"cloze, own story, metric of the writing {lam}"] = a; cand[f"cloze, a stranger's, metric of the writing {lam}"] = c
        for n, D in cand.items():
            q = torch.zeros(len(f), device=0)
            for i in range(len(R)): t = st == i; q[t] = torch.einsum("nrpd,rpd->n", S[t], D[i])
            r = np.array(rho(q, st, f)); O[f"{where} | {n}"] = over_events(lambda i: np.nanmean(r[i]), e); print(f"{where:16s} {n:48s} efficiency inside a story", O[f"{where} | {n}"], flush=True)
        del S
    lv = np.array([np.nanmean([f0[j] for j, t in enumerate(Z["jobs"]) if t["i"] == i and t["arm"] == "none|"]) for i in range(len(R))]); O["log-odds against the level of the rating, over stories"] = round(float(np.corrcoef(lv, C["L"].numpy())[0, 1]), 3); print("log-odds against level", O["log-odds against the level of the rating, over stories"]); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name or out}_cloze.json", "w"), indent=1)


STATEMENTS = dict(feeling=(WORDS, FRAME), surprise=((("surprised", "not surprised"), ("astonished", "unmoved")), "{A} is {w} by it."), strength=((("strong", "weak"), ("calm", "shaken")), "{A} is {w}."), wanted=((("what", "not what"), ("exactly what", "the opposite of what")), "This is {w} {A} wanted."))


def held(m, g, H):
    """least cost under the metric with slope on g, and none on any of H [list of the same shape]: m(g) less what it would do to H"""
    d = m(g); dot = lambda a, b: (a * b).flatten(1).sum(1); M = [m(h) for h in H]; A = torch.stack([torch.stack([dot(h, x) for x in M], -1) for h in H], 1); c = torch.linalg.solve(A + 1e-6 * A.diagonal(dim1=1, dim2=2).mean() * torch.eye(len(H), device=A.device), torch.stack([dot(h, d) for h in H], -1)[..., None])[..., 0]; return d - sum(c[:, j].view(-1, 1, 1, 1) * M[j] for j in range(len(H)))


def maker(b, out, how, lam=1., kinds=SPAN):
    """-> f(R): an edit for every story of R, [parts, stories, kinds, width], each with first-order cost 1/2 nat under the metric of the bank's texts.
    how: words apart by ", ": "own" or "stranger"; "metric"; "B held" (the same statement about the other person gets no slope); a key of STATEMENTS (default: feeling); "about B" """
    model = b.name; Z = load(model, out); _, _, sc = natural(model, out); sp = [ROLES.index(r) for r in kinds]; _, _, _, _, S, _ = centred(dict(Z, S=Z["S"][:, sp])); del Z; S = S.cuda(); sc = sc.cuda()[:, 0][None, None]; m = metric(S, sc, lam); how = how.split(", "); what = next((w for w in how if w in STATEMENTS), "feeling"); words, frame = STATEMENTS[what]
    def f(R):
        g = own(b, R, words=words, frame=frame, who="b" if "about B" in how else "a")[0][:, sp].float().cuda(); e = [r["k"] for r in R]; n = len(R)
        if "stranger" in how: g = g[torch.tensor([next((j % n for j in range(i + 1, i + n) if e[j % n] != e[i]), (i + 1) % n) for i in range(n)], device=0)]
        H = [own(b, R, words=words, frame=frame, who="b")[0][:, sp].float().cuda()] if "B held" in how else []; d = held(m, g, H) if H else m(g) if "metric" in how else g * sc ** 2; q = torch.einsum("nrpd,mrpd->nm", S, d); return (d / q.pow(2).mean(0).sqrt().view(-1, 1, 1, 1)).permute(2, 0, 1, 3)
    return f


if __name__ == "__main__": dict(grads=make, test=test)[sys.argv[1]](*sys.argv[2:])
