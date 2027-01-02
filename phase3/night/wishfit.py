"""N29: through which heads does a WISH act? Gradients taken in "add" mode at the places before the outcome (what the later words of the prompt read from them is included). Target: the rating of the text, with the sign turned where the event does not happen: what a wish moves and a mood cannot. Everything inside stories and on families left out.
    python -m phase3.night.wishfit MODEL SCORES [save]       -> results/.../wishfit.json; entries "wish, N heads that turn, before" and "wish, fit, before" in wish_directions.pt"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .few import choose
from .herit import contrasts, kernels, reml
from .wishlaw import foretold

BEFORE = ("motive stop", "bridge")


def main(model, src, save=""):
    from .preference import KINDS
    torch.set_num_threads(24); t0 = time.time(); F = f"{HERE}/data/phase3/{short(model)}/night/"; T = torch.load(F + f"{src}_scores.pt", mmap=True); J = T["jobs"]; use = [i for i, j in enumerate(J) if j["arm"] == "none|" and j["f"][0] == j["f"][0]]; ro = [T["roles"].index(q) for q in KINDS]; R = T["rows"]; f = np.array([J[i]["f"][0] for i in use]); st = np.array([J[i]["i"] for i in use]); k = np.array([R[i]["k"] for i in st]); well = np.array([R[i]["well"] for i in st]); S = T["S"][use][:, ro].float(); O = {}
    W = torch.load(F + "wish_directions.pt"); c = torch.load(F + "n3_directions.pt")["channel, mean"]["D"].float(); z = torch.zeros(c.shape[0], len(KINDS), c.shape[2]); z[:, 2:] = c
    for n, D in [(n, e["D"].float()) for n, e in W.items()] + [("(feeling behind: channel, mean)", z)]: O[n] = foretold(torch.einsum("nkpd,pkd->n", S, D).numpy(), f, st, k, well); print(f"{n:40s}", O[n], flush=True)
    u, ix = np.unique(st, return_inverse=True); ix = torch.tensor(ix); cnt = torch.bincount(ix).double(); mean = lambda v: torch.zeros(len(u), *v.shape[1:], dtype=v.dtype).index_add_(0, ix, v) / cnt.view(-1, *[1] * (v.dim() - 1)).to(v.dtype); S -= mean(S)[ix]; y = torch.tensor(f); y = y - mean(y)[ix]; h = torch.tensor(np.where(well, 1., -1.)); turn, mood = (y * h), y; corr = lambda a, b: round(float(torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1]), 3)
    D = W["wish, block, before"]["D"].float()[:, :2]; B = S[:, :2]; P, _, w = D.shape; per = w // 128; X = torch.cat([torch.einsum("nkhd,khd->nkh", B[:, :, p].reshape(len(B), 2, per, 128), D[p].view(2, per, 128)) for p in range(P)], 2); X1 = X.sum(1).double(); nm = lambda j: f"{'kv'[(j // per) % 2]}{j // per // 2}.{j % per}"; M = (1, 2, 4, 6, 8, 12, 16)          # one number a head: the donors' mean at both places
    al = [(corr(X1[:, j], turn), corr(X1[:, j], mood)) for j in range(X1.shape[1])]; o = sorted(range(len(al)), key=lambda j: -al[j][0]); O["heads that turn most, alone (turn, mood)"] = {nm(j): al[j] for j in o[:14]}; print("alone", O["heads that turn most, alone (turn, mood)"], flush=True)
    fold = torch.tensor(k % 6); pr = {m: torch.zeros_like(turn) for m in M}; picks = []
    for i in range(6):
        te = fold == i; t, a = choose(X1[~te], turn[~te], max(M)); picks.append([nm(j) for j in t[:6]])
        for m in M: pr[m][te] = X1[te][:, t[:m]] @ a[m - 1]
    O["chosen heads, families left out"] = {m: dict(turn=corr(pr[m], turn), mood=corr(pr[m] * h, mood * 0 + y) if 0 else corr(pr[m], mood)) for m in M}; O["picks by fold"] = picks; O["all heads as they are"] = dict(turn=corr(X1.sum(1), turn), mood=corr(X1.sum(1), mood), values=corr(X1[:, [j for j in range(X1.shape[1]) if (j // per) % 2]].sum(1), turn), keys=corr(X1[:, [j for j in range(X1.shape[1]) if not (j // per) % 2]].sum(1), turn)); print(O["all heads as they are"], O["chosen heads, families left out"], picks, flush=True)
    sc = torch.tensor([float(D[p].pow(2).mean().sqrt().clamp(min=1e-5)) for p in range(P)]); lam = (.3, 1., 3., 10.); E = {}
    for name, G in (("values", B[:, :, 1::2] * sc[1::2][None, None, :, None]), ("keys and values", B * sc[None, None, :, None]), ("values, full stop only", B[:, :1, 1::2] * sc[1::2][None, None, :, None])):
        x = G.flatten(1); K = (x @ x.T).double(); K /= K.diagonal().mean(); q = {l: torch.zeros_like(turn) for l in lam}
        for i in range(6):
            te = fold == i; a = torch.nonzero(~te)[:, 0]
            for l in lam: q[l][te] = K[te][:, ~te] @ torch.linalg.solve(K[a][:, a] + l * torch.eye(len(a), dtype=K.dtype), turn[~te])
        C = contrasts(st); yy = np.concatenate([p.T @ turn.numpy()[i] for i, p in C]); v, se, ll = reml(yy, [kernels(K.numpy(), st, k, C)[0]]); O[f"fit, {name}"] = dict(turn={l: corr(q[l], turn) for l in lam}, mood={l: corr(q[l], mood) for l in lam}, ceiling=round(float(np.sqrt(v[0])), 3), part=round(float(v[0]), 3), se=round(float(se[0]), 3)); print("fit", name, O[f"fit, {name}"], round(time.time() - t0), "s", flush=True)
        if name == "values": l = max(lam, key=lambda l: corr(q[l], turn)); a = torch.linalg.solve(K + l * torch.eye(len(K), dtype=K.dtype), turn).float(); V = torch.einsum("n,nkpd->pkd", a, G) * sc[1::2][:, None, None]; E["fit"] = V
    if save:
        t, a = choose(X1, turn, max(M)); O["picks"] = [nm(j) for j in t]; print("picks", O["picks"])
        for m in (4, 8):
            g = torch.zeros(P * per); g[t[:m]] = a[m - 1].float(); V = torch.zeros(P, len(KINDS), w); V[:, :2] = (D.view(P, 2, per, 128) * g.view(P, 1, per, 1)).reshape(P, 2, w); W[f"wish, {m} heads that turn, before"] = dict(D=V / V.norm() * D.norm() / 3)
        V = torch.zeros(P, len(KINDS), w); V[1::2, :2] = E["fit"]; W["wish, fit, before"] = dict(D=V / V.norm() * D.norm() / 3); torch.save(W, F + "wish_directions.pt"); print("saved", [n for n in W if "turn" in n or "fit" in n])
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/wishfit{'_' + src if src != 'n3w' else ''}.json", "w"), indent=1); print(round(time.time() - t0), "s")


if __name__ == "__main__": main(*sys.argv[1:])
