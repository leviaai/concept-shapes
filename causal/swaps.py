"""The swap in lens directions, over its whole range of strengths, and two versions that know where the values lie.
    python -m causal.swaps MODEL        -> results/causal/swaps_<model>.json

The sentences, the split (fit, validation, test) and the numbers are those of shapes/steer.py: reach = share of the way to the right answer, clean = the same, counting only sentences that keep name and city.
  exchange   the old swap: the contrast d'h of the two words is multiplied by 1 - 2a. a = 1 is the exact swap; the old runs tried 2, 4, 8, 16
  centred    the same with h - mu, mu = mean state of all values in the sentences for fitting: a mirror through the middle of the values and not through the origin
  set        the contrast is set to where the asked-for value lies (its mean in the sentences for fitting): h + a d (c_target - d'(h - mu))
  set span   the same for all coordinates in the span of the lens directions of all values
One layer each, or (`band`) the same at every second layer from a tenth to half of the depth, as J++'s own swaps do. Directions: J++ (lens.py); `means`: differences of the values' mean states, the control without a lens"""
import argparse, json, os
import torch
from shapes.lens import vectors
from shapes.record import HERE
from shapes.steer import TASK, Bench, Lab, better
from .maths import mirror, set_to

PARTS = (.125, .25, .5, .75, 1, 1.25, 1.5, 2, 4, 8, 16); short = lambda m: m.split("/")[-1]


def edit_of(kind, V, H, nxt, a):
    """V [values, width]: directions; H [sentences, values, width]: states for fitting"""
    V, H = V.double().cuda(), H.double().cuda(); mu = H.mean((0, 1)); C = H.mean(0) - mu; Q = torch.linalg.qr((V - V.mean(0)).T)[0][:, :len(V) - 1] if kind == "set span" else None

    def edit(h, v):
        h = h.double(); out = h.clone()
        for s in v.unique().tolist():
            i, t = v == s, nxt(s)
            if kind == "set span": out[i] = h[i] + a * (C[t] @ Q - (h[i] - mu) @ Q) @ Q.T; continue
            d = mirror(V[s], V[t])
            if kind == "set": out[i] = set_to(h[i], d, mu, C[t] @ d, a)
            else: x = h[i] - (mu if kind == "centred" else 0); out[i] = h[i] - 2 * a * (x @ d)[:, None] * d
        return out.float()
    return edit


def go(lab, name):
    B = Bench(lab, name); n = len(lab.L); band = tuple(range(round(.1 * n), round(.5 * n) + 1, 2)); L = sorted({*B.layers, *band}); D = {"J++": vectors(lab, B.words, B.H, L, ("J++",))["J++"], "means": {l: B.H[:, :, l].mean(0).cuda() for l in L}}; R = {}
    for w, V in D.items():
        for kind in ("exchange", "centred", "set", "set span"):
            curve = {}
            for where in ("one layer", "band"):
                T = []
                for a in PARTS:
                    for l in (B.layers if where == "one layer" else [band]):
                        if where == "band" and a > 4: continue
                        e = edit_of(kind, V[l], B.H[:, :, l], B.nxt, a) if where == "one layer" else tuple(edit_of(kind, V[q], B.H[:, :, q], B.nxt, a) for q in band); T.append((B.judge("val", l, e), l, a, e))
                best = max(T, key=better); r = B.judge("test", best[1], best[3]); small = max([t for t in T if t[2] <= 1], key=better); big = max([t for t in T if t[2] >= 2], key=better); g = lambda t: dict(B.judge("test", t[1], t[3]), layer=t[1], part=t[2]); curve = {str(a): max([t for t in T if t[2] == a], key=better)[0] for a in PARTS if any(t[2] == a for t in T)}
                R[f"{w}, {kind}, {where}"] = dict(r, layer=best[1], part=best[2], up_to_1=g(small), from_2=g(big), validation={a: dict(reach=v["reach"], clean=v["clean"], kl=v["kl"]) for a, v in curve.items()})
                print(f"{name:12s} {w:5s} {kind:9s} {where:9s} part {best[2]:<5g} reach {r['reach']:5.2f} clean {r['clean']:5.2f} KL {r['kl']:.3f} | up to 1: {R[f'{w}, {kind}, {where}']['up_to_1']['clean']:5.2f}  from 2: {R[f'{w}, {kind}, {where}']['from_2']['clean']:5.2f} | " + " ".join(f"{a}:{v['clean']:.2f}" for a, v in curve.items()), flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); os.makedirs(f"{HERE}/results/causal", exist_ok=True); O = dict(model=a.model, chosen_on="validation sentences (shapes/steer.py)", numbers="test sentences")
    for n in a.concepts.split(","): O[n] = go(lab, n); json.dump(O, open(f"{HERE}/results/causal/swaps_{short(a.model)}.json", "w"), indent=1)
