"""N24: an edit of what A WANTED, made before anything has happened. Donors: A wanted the event / did not want it, whatever came of it (half the difference, 192 bank stories), at the full stop of the sentence that holds the motive (in the edited story: of a neutral one), at the sentence between motive and outcome ("bridge") and at A's stretch.
    python -m phase3.night.preference MODEL     -> entries "wish, ..." in wish_directions.pt with kinds (motive stop, bridge, SPAN)"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .byagree import agreement
from .directions import stretch
from .score import SPAN

KINDS = ("motive stop", "bridge", *SPAN)


def main(model, heads="8", size=48):
    from . import configs
    from .engine import Model, Prompts
    b = Model(model); R = configs.n3p(b)["rows"]; each = []
    for at in range(0, len(R), size):
        r = R[at:at + size]; V = {}
        for q in ("good", "bad"): P = Prompts(b, [x["pieces"][q] for x in r]); W = stretch(P, r, KINDS); W = W / W.sum(1, keepdim=True).clamp(min=1); K = P.record(); V[q] = torch.stack([torch.einsum("ncr,ncd->nrd", W[:, :-1], K[p].float()) for p in b.parts], 1)
        s = torch.tensor([1. if x["well"] else -1. for x in r], device=0).view(-1, 1, 1, 1); each.append((.5 * s * (V["good"] - V["bad"])).half().cpu())
    E = torch.cat(each).float(); k = np.array([x["k"] for x in R]); L, per = len(b.L), b.d // 128; O, T = {}, {}; n = int(heads); m = E.mean(0)
    for name, cut in (("motive stop", slice(0, 1)), ("before", slice(0, 2)), ("before and behind", slice(0, 7)), ("behind", slice(2, 7))):
        D = torch.zeros_like(m); D[:, cut] = m[:, cut]; T[f"wish, block, {name}"] = dict(D=D); a = {}
        for part, j in (("values", 1), ("keys", 0)): X = E[:, j::2][:, :, cut].mean(2).reshape(len(E), L * per, 128); a[part] = agreement(X, k); a[part][:per] = -1
        o = a["values"].argsort(descending=True)[:n]; D = torch.zeros_like(m); sd = E[:, 1::2][:, :, cut].mean(2).reshape(len(E), L * per, 128).norm(dim=2).mean(0)
        for q in o: q = int(q); l, h = q // per, q % per; v = m[2 * l + 1, cut, h * 128:(h + 1) * 128].mean(0); D[2 * l + 1, cut, h * 128:(h + 1) * 128] = v / sd[q] * sd[o].mean()
        T[f"wish, {n} heads, {name}"] = dict(D=D); O[name] = dict(agreement_mean={p: round(float(x[per:].mean()), 3) for p, x in a.items()}, best=[f"v{int(q) // per}.{int(q) % per} {float(a['values'][q]):.2f}" for q in o]); print(name, O[name], flush=True)
    torch.save(T, f"{HERE}/data/phase3/{short(model)}/night/wish_directions.pt"); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/wish_directions.json", "w"), indent=1); print("saved", list(T))


if __name__ == "__main__": main(*sys.argv[1:])
