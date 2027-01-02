"""Finding the heads without ratings: value heads in which donors of different families agree most, mean donor in each, each head in units of what it does to the writing. Foretold efficiency (families left out of the donors), beside random heads and the five of the channel.
    python -m phase3.night.byagree MODEL OUT [save N]"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def agreement(E, k):
    """E [donors, heads, 128] -> [heads]: mean inner product between families over the mean square of one family"""
    M = torch.stack([E[k == f].mean(0) for f in np.unique(k)]); n = len(M); s = M.sum(0); own = (M * M).sum((0, 2)); return ((s * s).sum(1) - own) / (n - 1) / own.clamp(min=1e-12)


def main(model, out, save="", N="8"):
    from .geom import centred, load
    from .score import SPAN
    torch.set_num_threads(24); F = f"{HERE}/data/phase3/{short(model)}/night/"; P = torch.load(F + out + "_pairs.pt"); kd = np.array(P["k"]); E = P["each"].float()[:, 1::2].mean(2); L = E.shape[1]; E = E.view(len(E), L, -1, 128).flatten(1, 2); H = E.shape[1]; per = H // L; Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]][:, :, 1::2].float().sum(1, keepdim=True); _, _, k, f, S, _ = centred(Z); S = S[:, 0].view(len(S), H, 128); k = k.numpy(); f = f.numpy(); fam = np.unique(k); g = np.random.default_rng(0); fo = {int(v): i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[int(v)] for v in k]); fd = np.array([fo.get(int(v), 0) for v in kd]); O = {}; c = lambda p: round(float(np.corrcoef(p, f)[0, 1]), 3)
    def along(d, tr): q = torch.einsum("nhd,hd->nh", S, d); return q / q[tr].std(0).clamp(min=1e-9)          # what each head's vector does, in units of its own spread on the other families: equal nats a head
    for how in ("agreement", "random"):
        for n in (1, 2, 4, 8, 16, 32, 64):
            R = []
            for rep in range(1 if how == "agreement" else 20):
                p = np.zeros(len(f))
                for i in range(6): tr, te = fold != i, fold == i; d = E[fd != i].mean(0); a = agreement(E[fd != i], kd[fd != i]); a[:per] = -1; h = a.topk(n).indices if how == "agreement" else torch.tensor(np.random.default_rng(100 * rep + n).permutation(np.arange(per, H))[:n]); p[te] = along(d, tr)[te][:, h].sum(1).numpy()
                R.append(c(p))
            O[f"{how}, {n}"] = round(float(np.mean(R)), 3); print(how, n, "heads:", O[f"{how}, {n}"], "" if how == "agreement" else f"best of 20 {max(R)}", flush=True)
    a = agreement(E, kd); a[:per] = -1; o = a.argsort(descending=True)[:16]; O["heads"] = [f"v{int(j) // per}.{int(j) % per}" for j in o]; print("by agreement", O["heads"]); five = torch.tensor([18 * per + 1, 19 * per + 3, 16 * per, 18 * per + 2, 14 * per + 3]) if per == 4 else None
    if five is not None: p = np.zeros(len(f)); [p.__setitem__(fold == i, along(E[fd != i].mean(0), fold != i)[fold == i][:, five].sum(1).numpy()) for i in range(6)]; O["the five"] = c(p); print("the five of the channel (chosen with ratings)", O["the five"])
    if save: d = E.mean(0); u = torch.einsum("nhd,hd->nh", S, d).std(0); D = torch.zeros(2 * L, len(SPAN), per * 128); [D[2 * (int(j) // per) + 1].__setitem__((slice(None), slice(int(j) % per * 128, (int(j) % per + 1) * 128)), d[j] / u[j]) for j in o[:int(N)]]; T = torch.load(F + out + "_directions.pt"); T[f"mean, {N} heads by agreement"] = dict(D=D); torch.save(T, F + out + "_directions.pt"); print("saved")
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_byagree.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
