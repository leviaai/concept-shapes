"""Edits confined to a few value heads, one vector a head, the same for every token they are written on.
    python -m phase3.night.channel MODEL OUT "18.1,19.3,16.0,18.2,14.3"      adds to OUT_directions.pt: "channel, mean" (mean donor), "channel, fit" (regression of the rating inside each head, from OUT_headmap.pt), "v18.1, mean", "v18.1, fit"
Heads are put together in units of what each does to the writing (one nat for each to first order), not of their raw size."""
import json, sys
import torch
from shapes.record import HERE
from phase2.emotion import short
from .geom import centred, load
from .score import SPAN


def main(model, out, heads):
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; H = [tuple(map(int, h.split("."))) for h in heads.split(",")]; E = torch.load(F + "_directions.pt"); M = torch.load(F + "_headmap.pt", weights_only=False); D = E["mean difference"]["D"].float(); P, R, W = D.shape; w = W // M["B"].shape[1]; Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float().sum(1, keepdim=True)[:, :, 1::2]; ix, st, k, f, S, _ = centred(Z); S = S[:, 0]; N = M["names"].index("happy"); c = lambda a: round(float(torch.corrcoef(torch.stack([a, f]))[0, 1]), 3)
    def block(get):
        O = torch.zeros(P, R, W)
        for l, h in H: v = get(l, h); v = v / (S[:, l, h * w:(h + 1) * w] @ v).pow(2).mean().sqrt(); O[2 * l + 1, :, h * w:(h + 1) * w] = v
        return O
    mean, fit = block(lambda l, h: D[2 * l + 1, :, h * w:(h + 1) * w].mean(0)), block(lambda l, h: M["B"][2 * l + 1, h, :, N]); l, h = H[0]; one = lambda B: (lambda O: (O[2 * l + 1].__setitem__((slice(None), slice(h * w, (h + 1) * w)), B[2 * l + 1, :, h * w:(h + 1) * w]), O)[1])(torch.zeros(P, R, W)); new = {"channel, mean": mean, "channel, fit": fit, f"v{l}.{h}, mean": one(mean), f"v{l}.{h}, fit": one(fit)}
    for n, B in new.items(): print(f"{n:16s} slope correlation (not held out for the fits)", c(torch.einsum("npd,pd->n", S, B[1::2, 0])), "numbers", int((B[:, 0] != 0).sum()))
    E = torch.load(F + "_directions.pt"); E.update({n: dict(D=B) for n, B in new.items()}); torch.save(E, F + "_directions.pt")


def concepts(model, out, names, m=5):
    """for every concept the five value heads that carry it best, one vector a head from the regression of its own rating -> OUT_concept_directions.pt"""
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; M = torch.load(F + "_headmap.pt", weights_only=False); A = torch.tensor(M["A"]); P = A.shape[0]; h0 = A.shape[1]; Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float().sum(1, keepdim=True)[:, :, 1::2]; _, _, _, f, S, _ = centred(Z); S = S[:, 0]; W = S.shape[-1]; w = W // h0; E = {}
    for t in names.split(";"):
        q = M["names"].index(t); best = A[1::2, :, q].nan_to_num(-1).flatten().argsort(descending=True)[:int(m)].tolist(); O = torch.zeros(P, len(SPAN), W)
        for i in best: l, h = divmod(i, h0); v = M["B"][2 * l + 1, h, :, q]; O[2 * l + 1, :, h * w:(h + 1) * w] = v / (S[:, l, h * w:(h + 1) * w] @ v).pow(2).mean().sqrt()
        E[t] = dict(D=O); print(f"{t:24s} heads", [f"v{i // h0}.{i % h0}" for i in best], "slope correlation with happy", round(float(torch.corrcoef(torch.stack([torch.einsum("npd,pd->n", S, O[1::2, 0]), f]))[0, 1]), 3))
    torch.save(E, F + "_concept_directions.pt")


def refit(model, out, more, heads, name="channel, fit 2"):
    """the same with more texts: scores of OUT and MORE joined; the regression is tested on families left out, heads one by one and together, mean donor beside it -> adds `name` to OUT_directions.pt"""
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; H = [tuple(map(int, h.split("."))) for h in heads.split(",")]; f0, S0, k0 = [], [], []
    for o in (out, *more.split("+")): Z = load(model, o); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float().sum(1, keepdim=True)[:, :, 1::2]; _, _, k, f, S, _ = centred(Z); f0.append(f); S0.append(S[:, 0]); k0.append(k)
    f, S, k = torch.cat(f0), torch.cat(S0), torch.cat(k0); E = torch.load(F + "_directions.pt"); D = E["mean difference"]["D"].float(); P, R, W = D.shape; w = W // (4 if W == 512 else W // 128); c = lambda a, b=f, m=None: round(float(torch.corrcoef(torch.stack([a, b]) if m is None else torch.stack([a[m], b[m]]))[0, 1]), 3); O = torch.zeros(P, R, W); held, don = torch.zeros(len(f)), torch.zeros(len(f)); print("texts", len(f), "families", len(torch.unique(k)))
    for l, h in H:
        x = S[:, l, h * w:(h + 1) * w]; r = {}; A, g = x.T @ x, x.T @ f; fam = torch.unique(k); fold = {int(v): i % 6 for i, v in enumerate(fam)}; fo = torch.tensor([fold[int(v)] for v in k])
        for lam in (1., 3., 10., 30.):
            y = torch.zeros_like(f); M = lam * A.diagonal().mean() * torch.eye(w)
            for i in range(6): te = fo == i; v = torch.linalg.solve(A - x[te].T @ x[te] + M, g - x[te].T @ f[te]); y[te] = x[te] @ v / (x[~te] @ v).pow(2).mean().sqrt()
            r[lam] = (c(y), y)
        lam = max(r, key=lambda q: r[q][0]); held += r[lam][1]; v = torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(w), g); O[2 * l + 1, :, h * w:(h + 1) * w] = v / (x @ v).pow(2).mean().sqrt(); m = D[2 * l + 1, :, h * w:(h + 1) * w].mean(0); u = x @ m; don += u / u.pow(2).mean().sqrt(); print(f"v{l}.{h} held out {r[lam][0]} (ridge {lam}) | mean donor {c(u)} | cosine of the two {float(torch.nn.functional.cosine_similarity(v, m, dim=0)):+.2f}")
    old = k < 100; print("together, held out", c(held), "| mean donor", c(don), "| on the first families", c(held, f, old), c(don, f, old), "| on the new ones", c(held, f, ~old), c(don, f, ~old)); E = torch.load(F + "_directions.pt"); E[name] = dict(D=O); torch.save(E, F + "_directions.pt"); json.dump(dict(texts=len(f), held_out=c(held), mean_donor=c(don), new_families=dict(fit=c(held, f, ~old), mean_donor=c(don, f, ~old))), open(f"{HERE}/results/phase3/{short(model)}/night/{out}_refit.json", "w"), indent=1)


def donors(model, out, heads, conf="n3p"):
    """the recipe without ratings, gradients or fits: say the concept in the text in two ways, take the mean difference in the five heads (found for happiness), one vector a head -> "NAME, donors" in OUT_concept_directions.pt"""
    from . import configs
    from .directions import means
    from .engine import Model
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}"; H = [tuple(map(int, h.split("."))) for h in heads.split(",")]; Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]].float().sum(1, keepdim=True)[:, :, 1::2]; _, _, _, _, S, _ = centred(Z); S = S[:, 0]; w = 128; b = Model(model); R = getattr(configs, conf)(b)["rows"]; E = torch.load(F + "_concept_directions.pt"); happy = torch.load(F + "_directions.pt")["channel, mean"]["D"]; V = {"happy": happy}
    for c, (hi, lo) in configs.STATED.items():
        for r in R: r["pieces"]["good"], r["pieces"]["bad"] = ([(g, " " + x.replace("{A}", r["a"]) if g == "motive" else t) for g, t in r["pieces"]["none"]] for x in (hi, lo))
        m, _, _ = means(b, R); m = m.cpu(); O = torch.zeros_like(m)
        for l, h in H: v = m[2 * l + 1, :, h * w:(h + 1) * w].mean(0); O[2 * l + 1, :, h * w:(h + 1) * w] = v / (S[:, l, h * w:(h + 1) * w] @ v).pow(2).mean().sqrt()
        E[f"{c}, donors"] = dict(D=O); V[c] = O
    N = list(V); X = torch.stack([V[n][:, 0].flatten().float() for n in N]); X = X / X.norm(dim=1, keepdim=True); print("cosines of the donors' channel vectors", N); print((X @ X.T).numpy().round(2)); torch.save(E, F + "_concept_directions.pt")


if __name__ == "__main__": dict(concepts=concepts, refit=refit, donors=donors)[sys.argv[1]](*sys.argv[2:]) if sys.argv[1] in ("concepts", "refit", "donors") else main(*sys.argv[1:])
