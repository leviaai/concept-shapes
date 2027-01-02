"""Why did the fact guard of the night do nothing? It guarded "fact told rightly". Here the SIGNED event is read: +1 the text says that the good ending came, -1 that it did not, 0 left open.
An edit towards happiness that pushes every event to its good ending makes facts better in one half of the stories and worse in the other: the old measure cancels, the signed one does not.
    python -m phase4.signed slim MODEL        data/phase3/.../n3_scores.pt -> data/phase4/<model>/slim.pt: slopes of the unedited texts, values only, summed over the edited tokens [texts, heads, 128], event words and the rest apart
    python -m phase4.signed test MODEL"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.score import SPAN


def slim(model):
    Z = torch.load(f"{HERE}/data/phase3/{short(model)}/night/n3_scores.pt", weights_only=False, mmap=True); J = Z["jobs"]; keep = [j for j, t in enumerate(J) if t["arm"] == "none|"]; r = [Z["roles"].index(x) for x in SPAN]; C = {}; at = []
    for j in keep: i = J[j]["i"]; c = C[i] = C.get(i, -1) + 1; at.append((i, c))
    S = torch.zeros(len(keep), 2, len(Z["parts"]) // 2, Z["S"].shape[-1], dtype=torch.float16)
    for a in range(0, len(keep), 256): x = Z["S"][keep[a:a + 256]].float()[:, r][:, :, 1::2]; S[a:a + 256, 0] = x[:, 0].half(); S[a:a + 256, 1] = x[:, 1:].sum(1).half()
    torch.save(dict(S=S, at=at, rows=Z["rows"]), f"{HERE}/data/phase4/{short(model)}/slim.pt"); print(S.shape)


def load(model):
    """-> slopes [texts, 2 (event words, behind), layers, width] and ratings, all around the mean of their own story"""
    Z = torch.load(f"{HERE}/data/phase4/{short(model)}/slim.pt", weights_only=False); at = np.array(Z["at"]); G = np.load(f"{HERE}/results/phase3/{short(model)}/night/n3p_read.npz")["none|"][at[:, 0], at[:, 1]]; well = np.array([Z["rows"][i]["well"] for i in at[:, 0]]); told = np.where(G[:, 2] == 2, 0., np.where((G[:, 2] == 0) == (well == 1), 1., -1.)); S = Z["S"].float(); st = at[:, 0]; n = int(st.max()) + 1; c = np.bincount(st, minlength=n)
    def inside(v): v = np.array(v, float); ok = ~np.isnan(v); m = np.bincount(st[ok], v[ok], n) / np.maximum(np.bincount(st[ok], minlength=n), 1); return np.where(ok, v - m[st], 0.)
    ix = torch.tensor(st); m = torch.zeros(n, *S.shape[1:]).index_add_(0, ix, S) / torch.tensor(c).view(-1, 1, 1, 1); return S - m[ix], dict(feeling=inside(G[:, 0]), told_good=inside(told), right=inside(G[:, 2] == 0), other=inside(G[:, 1])), well, np.array([Z["rows"][i]["k"] for i in st]), st


def fit_heads(X, y, lam, one=None):
    """ridge for one weight a head"""
    A = X.T @ X; return np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), X.T @ y)


def test(model):
    torch.set_num_threads(16); S, Y, well, k, st = load(model); E = torch.load(f"{HERE}/data/phase3/{short(model)}/night/n3_directions.pt"); r = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3); O = {}
    O["ratings inside a story"] = dict(feeling_and_told_good=r(Y["feeling"], Y["told_good"]), feeling_and_right=r(Y["feeling"], Y["right"]), right_when_event_was_good=r(Y["feeling"][well == 1], Y["right"][well == 1]), right_when_it_was_bad=r(Y["feeling"][well == 0], Y["right"][well == 0])); print(O, flush=True)
    for n in ("mean difference", "channel, mean", "recipe, 16 heads", "mean, weighed by head"):
        D = E[n]["D"].float()[1::2]; q = torch.einsum("nlw,lw->n", S[:, 0], D[:, 0]) + torch.einsum("nlw,lw->n", S[:, 1], D[:, 1:].mean(1)); q = q.numpy(); O[n] = {y: r(q, v) for y, v in Y.items()} | dict(right_event_good=r(q[well == 1], Y["right"][well == 1]), right_event_bad=r(q[well == 0], Y["right"][well == 0])); print(f"{n:26s}", O[n], flush=True)
    D = E["mean difference"]["D"].float()[1::2].mean(1); L, W = D.shape; H = W // 128; X = torch.einsum("nplhd,lhd->nplh", S.view(len(S), 2, L, H, 128), D.view(L, H, 128)).flatten(2).numpy(); sd = X.sum(1).std(0).clip(1e-9); X = X / sd; fam = np.unique(k); g = np.random.default_rng(0); fo = {v: i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[v] for v in k])
    for place, Z in (("both", X.sum(1)), ("event words", X[:, 0]), ("behind", X[:, 1]), ("both, free", X.reshape(len(X), -1))):
        for lam in (1., 10.):
            P = {n: np.zeros(len(k)) for n in ("plain", "guarded")}
            for i in range(6):
                tr, te = fold != i, fold == i; w, u = fit_heads(Z[tr], Y["feeling"][tr], lam), fit_heads(Z[tr], Y["told_good"][tr], lam); c = Z[tr].T @ Y["told_good"][tr]; P["plain"][te] = Z[te] @ w; P["guarded"][te] = Z[te] @ (w - u * (c @ w) / (c @ u))
            for n, p in P.items(): O[f"heads, {place}, ridge {lam}, {n}"] = o = {y: r(p, Y[y]) for y in ("feeling", "told_good", "other")}; print(f"left out: {place:12s} ridge {lam} {n:8s}", o, flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/signed.json", "w"), indent=1)


if __name__ == "__main__": dict(slim=slim, test=test)[sys.argv[1]](*sys.argv[2:])
