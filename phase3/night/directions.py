"""N4: candidate edits for the tokens of A's outcome and aftermath (five kinds of tokens, so that any sentence will do), all made on the bank families.
    python -m phase3.night.directions pairs MODEL OUT      -> data/.../OUT_pairs.pt
    python -m phase3.night.directions MODEL OUT [LAM LAM_SPAN LAM_RAW]      -> data/.../OUT_directions.pt   {name: dict(D [parts, kinds, width]) or dict(S [kinds, width], layer)}"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .geom import by_family, centred, load
from .score import ROLES, SPAN, roles

LAYER = 15


def stretch(P, R, kinds=SPAN): M = roles(P, R); return torch.stack([M == ROLES.index(k) for k in kinds], -1).float()


def stretch_b(P, R):
    """the same five kinds on the sentences of the OTHER person: what happened to B, and what follows it. The last but one sentence is taken as the outcome (frame) or everything up to the last stop but one (prose)"""
    M = P.at(("B",)); stop = M & P.has([["."]] * P.n); name = M & P.has([[" " + r["b"], r["b"]] for r in R]); W = torch.zeros(*M.shape, len(SPAN), device=0); k = {s: i for i, s in enumerate(SPAN)}
    for i in range(P.n):
        c = torch.nonzero(M[i])[:, 0]; z = torch.nonzero(stop[i])[:, 0]; lo = int(z[-3]) + 1 if len(z) > 2 else int(c[0]); mid, end = int(z[-2]), int(z[-1]); W[i, lo:mid, k["outcome"]] = 1; W[i, mid, k["outcome stop"]] = 1; n = name[i].clone(); n[:mid] = False; W[i, mid + 1:end, k["after"]] = 1; W[i, n, k["after"]] = 0; W[i, n, k["after name"]] = 1; W[i, end, k["after stop"]] = 1
    return W


def means(b, R, size=48):
    """half the mean difference good - bad motive at each kind of token: entries, and the states behind LAYER"""
    from .engine import Prompts
    D, S, n, each = 0, 0, 0, []
    for at in range(0, len(R), size):
        r = R[at:at + size]; V = {}
        for q in ("good", "bad"):
            P = Prompts(b, [x["pieces"][q] for x in r]); W = stretch(P, r); W = W / W.sum(1, keepdim=True).clamp(min=1); st = []; h = b.L[LAYER].register_forward_hook(lambda _, __, o: st.append((o[0] if isinstance(o, tuple) else o).float()))
            try: K = P.record()
            finally: h.remove()
            V[q] = (torch.stack([torch.einsum("ncr,ncd->nrd", W[:, :-1], K[p].float()) for p in b.parts], 1), torch.einsum("ncr,ncd->nrd", W[:, :-1], st[0]))
        D = D + (V["good"][0] - V["bad"][0]).sum(0) / 2; S = S + (V["good"][1] - V["bad"][1]).sum(0) / 2; n += len(r); each.append((.5 * (V["good"][0] - V["bad"][0])).half().cpu())
    return D / n, S / n, torch.cat(each)


def pairs(model, out, conf="n3p"):
    """half differences between good and bad motive, story by story: the natural variation that sets the scale of every layer"""
    from . import configs
    from .engine import Model
    b = Model(model); R = getattr(configs, conf)(b)["rows"]; m, s, each = means(b, R, 48 if b.d <= 1024 else 8); torch.save(dict(k=[r["k"] for r in R], mean=m.cpu(), states=s.cpu(), each=each), f"{HERE}/data/phase3/{short(model)}/night/{out}_pairs.pt"); print("pairs", tuple(each.shape))


def natural(model, out):
    """-> differences [stories, parts, kinds, width], their root mean square for every part [parts, 1, 1]"""
    Z = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{out.split('+')[0]}_pairs.pt"); D = Z["each"].float(); return Z, D, D.pow(2).mean((0, 2, 3), keepdim=True)[0].sqrt().clamp(min=1e-4)


def solve(S, f, lam, scale=None):
    """F^-1 g with a ridge, lam in units of the mean diagonal. scale: root mean square of natural variation (the ridge then counts in these units). S [texts, kinds, parts, width] on the card -> [parts, kinds, width]"""
    if scale is not None: S = S * scale[:, 0][None, None]
    x = S.flatten(1); K = x @ x.T; a = torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=K.device), f); d = torch.einsum("n,nrpd->prd", a, S); return d if scale is None else d * scale


def features(S, D):
    """slope of the log-chance of every text along every natural difference: [texts, stories]"""
    return torch.einsum("nrpd,mprd->nm", S, D)


def in_span(S, f, D, lam):
    """the combination of natural differences that f follows most closely"""
    X = features(S, D); A = X.T @ X; c = torch.linalg.solve(A + lam * A.diagonal().mean() * torch.eye(len(A), device=A.device), X.T @ f); return torch.einsum("m,mprd->prd", c, D)


def main(model, out, lam=1., lam_span=1., raw=1., lam_values=10.):
    t0 = time.time(); lam, lam_span, raw, lam_values = float(lam), float(lam_span), float(raw), float(lam_values); P, D, sc = natural(model, out); D, sc = D.cuda(), sc.cuda(); Z = load(model, out); sp = [ROLES.index(r) for r in SPAN]; m = P["mean"].cuda(); O = {"mean difference": dict(D=m), "one layer": dict(S=P["states"], layer=LAYER)}; Z["S"] = Z["S"][:, sp]
    ix, story, k, f, S, _ = centred(Z); S, f = S.cuda(), f.cuda(); O["own, raw units"] = dict(D=solve(S, f, raw)); O["own, natural units"] = dict(D=solve(S, f, lam, sc)); O["own, in the span"] = dict(D=in_span(S, f, D, lam_span)); va = (torch.arange(len(sc), device=0) % 2).float().view(-1, 1, 1); O["own, values"] = dict(D=solve(S, f, lam_values, sc * va))
    one = lambda d: d.mean(1, keepdim=True).expand(-1, len(sp), -1).contiguous(); O["mean difference, one kind"] = dict(D=one(m)); S1 = S.sum(1, keepdim=True); O["own, in the span, one kind"] = dict(D=in_span(S1, f, D.mean(2, keepdim=True), lam_span).expand(-1, len(sp), -1).contiguous())        # every token of the stretch gets the same
    if any(j["arm"] == "visible|+" for j in Z["jobs"]):         # texts written under the motive too: all arms of a story together, around the story's mean
        J = [dict(j, arm="all") for j in Z["jobs"]]; _, _, _, f2, S2, _ = centred(dict(Z, jobs=J), ("all",)); S2, f2 = S2.cuda(), f2.cuda(); O["all, natural units"] = dict(D=solve(S2, f2, lam, sc)); O["all, in the span"] = dict(D=in_span(S2, f2, D, lam_span))
    u = lambda a: a / sc; c = lambda a, d: round(float((u(a) * u(d)).sum() / (u(a).norm() * u(d).norm())), 3); names = [n for n in O if "D" in O[n]]; C = {n: {q: c(O[n]["D"], O[q]["D"]) for q in names} for n in names}; print("cosines in natural units"); [print("  ", f"{n:22s}", list(v.values())) for n, v in C.items()]
    for n in names: q = torch.einsum("nrpd,prd->n", S, O[n]["D"]); print(f"   {n:22s} slope of f at one nat a text (first order)", round(float((q * f).mean() / (.5 * (q ** 2).mean()) ** .5), 3), flush=True)
    torch.save({n: {q: v.cpu() if torch.is_tensor(v) else v for q, v in e.items()} for n, e in O.items()}, f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt"); json.dump(dict(cosines=C, lam=[lam, lam_span, raw]), open(f"{HERE}/results/phase3/{short(model)}/night/{out}_directions.json", "w"), indent=1); print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": pairs(*sys.argv[2:]) if sys.argv[1] == "pairs" else main(*sys.argv[1:])
