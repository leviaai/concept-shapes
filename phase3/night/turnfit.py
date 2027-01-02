"""N30: the edit of a wish LEARNT from the model's own unedited texts. Gradients of the log-chance of a text at the value entries before the outcome, behind it, or both (read by the writer only, "late"); target = rating of the text, sign turned where the event does not happen. Ridge, families left out; every set also fitted to the plain rating (the feeling), for comparison.
    python -m phase3.night.turnfit MODEL SCORES [save]      -> results/.../turnfit.json; entries "wish, learnt, PLACE" in wish_directions.pt"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .herit import contrasts, kernels, reml


def main(model, src, save=""):
    from .directions import natural
    from .preference import KINDS
    torch.set_num_threads(24); t0 = time.time(); F = f"{HERE}/data/phase3/{short(model)}/night/"; T = torch.load(F + f"{src}_scores.pt", mmap=True); J = T["jobs"]; use = [i for i, j in enumerate(J) if j["arm"] == "none|" and j["f"][0] == j["f"][0]]; ro = [T["roles"].index(q) for q in KINDS]; R = T["rows"]; f = np.array([J[i]["f"][0] for i in use]); st = np.array([J[i]["i"] for i in use]); k = np.array([R[i]["k"] for i in st]); well = np.array([R[i]["well"] for i in st]); S = T["S"][use][:, ro][:, :, 1::2].float(); O = dict(texts=len(use)); _, _, sc = natural(model, "n3"); sc = sc[1::2, 0].view(-1, 1)
    u, ix = np.unique(st, return_inverse=True); ix = torch.tensor(ix); cnt = torch.bincount(ix).double(); mean = lambda v: torch.zeros(len(u), *v.shape[1:], dtype=v.dtype).index_add_(0, ix, v) / cnt.view(-1, *[1] * (v.dim() - 1)).to(v.dtype); S -= mean(S)[ix]; S *= sc[None, None]; y = torch.tensor(f); y = y - mean(y)[ix]; h = torch.tensor(np.where(well, 1., -1.)); corr = lambda a, b, i=slice(None): round(float(torch.corrcoef(torch.stack([a[i].double(), b[i].double()]))[0, 1]), 3)
    sets = dict(before=torch.stack([S[:, 0], S[:, 1]], 1), behind=S[:, 2:].sum(1, keepdim=True), both=torch.stack([S[:, 0], S[:, 1], S[:, 2:].sum(1)], 1)); fold = torch.tensor(k % 6); lam = (.3, 1., 3., 10., 30.); C = contrasts(st); W = torch.load(F + "wish_directions.pt"); ref = float(W["wish, block, before"]["D"].float().norm()) / 3; L, w = S.shape[2:]
    for place, G in sets.items():
        x = G.flatten(1); K = (x @ x.T).double(); K /= K.diagonal().mean()
        for target, t in (("wish", y * h), ("feeling", y)):
            q = {l: torch.zeros_like(t) for l in lam}
            for i in range(6):
                te = fold == i; a = torch.nonzero(~te)[:, 0]; A = K[a][:, a]; B = K[te][:, ~te]
                for l in lam: q[l][te] = B @ torch.linalg.solve(A + l * torch.eye(len(a), dtype=K.dtype), t[~te])
            l = max(lam, key=lambda l: corr(q[l], t)); yy = np.concatenate([p.T @ t.numpy()[i] for i, p in C]); v, se, ll = reml(yy, [kernels(K.numpy(), st, k, C)[0]]); g = np.random.default_rng(0); fam = np.unique(k); at = {z: np.flatnonzero(k == z) for z in fam}; bs = [corr(q[l], t, np.concatenate([at[z] for z in g.choice(fam, len(fam))])) for _ in range(500)]
            o = O[f"{target}, {place}"] = dict(left_out=corr(q[l], t), interval=np.round(np.percentile(bs, [2.5, 97.5]), 3).tolist(), ridge=l, the_other=corr(q[l], y if target == "wish" else y * h), happens=corr(q[l] * (h if target == "wish" else 1), y, well == 1), does_not=corr(q[l] * (h if target == "wish" else 1) * 1, y, well == 0), ceiling=round(float(np.sqrt(v[0])), 3), se_of_part=round(float(se[0]), 3)); print(target, place, o, round(time.time() - t0), "s", flush=True)
            if save and target == "wish":
                a = torch.linalg.solve(K + l * torch.eye(len(K), dtype=K.dtype), t).float(); V = torch.einsum("n,nkld->kld", a, G) * sc[None]; D = torch.zeros(2 * L, len(KINDS), w)
                if place != "behind": D[1::2, 0], D[1::2, 1] = V[0], V[1]
                if place != "before": D[1::2, 2:] = V[-1][:, None]
                W[f"wish, learnt, {place}"] = dict(D=D / D.norm() * ref); c = lambda A, B: round(float((A * B).sum() / A.norm() / B.norm()), 3); o["cosine with the donors' mean wish (values)"] = c(D[1::2], W["wish, block, before and behind"]["D"].float()[1::2] * (D[1::2] != 0)); p = D[1::2].pow(2).sum(1).view(L, -1, 128).sum(2); p = p / p.sum(); o["heads"] = {f"v{int(z) // p.shape[1]}.{int(z) % p.shape[1]}": round(float(p.flatten()[z]), 3) for z in p.flatten().argsort(descending=True)[:8]}; print("   ", o["cosine with the donors' mean wish (values)"], o["heads"], flush=True)
    if save: torch.save(W, F + "wish_directions.pt"); print("saved", [n for n in W if "learnt" in n])
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/turnfit.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
