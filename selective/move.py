"""S3 and S4: does a map that may reflect mend the months, and is a step a rule or a table? (Selective-steering.md, "Preserve what the edit leaves behind")
    python -m selective.move MODEL      -> results/selective/<model>/move.json

Sentences, questions and measure of causal/halfway.py: cyclic, share of answers that are the asked-for value; scales, 1 - |answer - wanted| / |answer before - wanted|; name and city kept. Layer chosen on validation sentences (steps +1, +2), numbers from test sentences.
  rotation   single steps, the affine fit that is forced to be a rotation (what we had)       free   the same fit, allowed to reflect
  address    reads the value as a place, moves it along the curve through the mean states, keeps the rest of the state; `address, noise` weighs directions by how much they vary within a value
Left out: one value at a time is missing from everything that is fitted; only steps from it and to it are counted. `full`: the same steps with nothing left out"""
import argparse, json, os
import torch
from causal.halfway import Parts
from shapes.fields import fit
from shapes.record import HERE
from shapes.steer import TASK, Lab
from .maths import Address, free, times

STEPS = (1, 2, 3, -3); KINDS = ("rotation", "free", "address", "address, noise"); short = lambda m: m.split("/")[-1]


def maker(H, V, ring):
    def make(kind, l, out=None):
        """-> e(h, s)"""
        keep = [v for v in range(V) if v != out]
        if kind in ("rotation", "free"):
            a = [v for v in range(V) if (ring or v + 1 < V) and out not in (v, (v + 1) % V)]; x, y = H[:, a, l].flatten(0, 1), H[:, [(v + 1) % V for v in a], l].flatten(0, 1); e = fit(x, y, "affine", 11) if kind == "rotation" else free(x, y, 11); return lambda h, s: times(e, s)(h)
        M = H[:, keep, l].double().mean(0).T; C = None
        if "noise" in kind: r = (H[:, keep, l].double() - M.T).flatten(0, 1); C = r.T @ r / len(r)
        A = Address(M, C, ridge=.1, at=keep, period=V if ring else None); return lambda h, s: A.transport(h, lambda p: p + s)
    return make


def counted(B, part, lo, src, s):
    """-> [sentences, values]: points won, points to win"""
    base = B.D[part][1]; S = torch.tensor(src, device=0); N = (S + s) % B.V; lo = lo.reshape(len(base), len(src), 3, -1); b = base[:, S]; ok = (lo[:, :, 1:].argmax(3) == b[:, :, 1:].argmax(3)).all(2); now, was, want = B.say(lo[:, :, 0]), B.say(b[:, :, 0]), B.say(base[:, N, 0])
    if B.ring: k = (was == S) & (want == N); return ((now == N) & ok & k).double(), k.double()
    far = (was - want).abs(); g = far - (now - want).abs(); return torch.where(ok, g, g.clamp(max=0)).double(), far.double()


def go(lab, name):
    B = Parts(lab, name); make = maker(B.H, B.V, B.ring); src = lambda s: [v for v in range(B.V) if B.ring or 0 <= v + s < B.V]; R = {}
    def run(part, l, e, s, S): w, f = counted(B, part, lab.run([p for p in B.D[part][0] if p[3] in S], l, lambda h, v: e(h, s)), S, s); return w, f
    share = lambda L: float(sum(w.sum() for w, _ in L) / max(float(sum(f.sum() for _, f in L)), 1e-9)); print(name, flush=True)
    for kind in KINDS:
        l = max(B.layers[:3], key=lambda l: share([run("val", l, make(kind, l), s, src(s)) for s in (1, 2)])); e = make(kind, l); R[kind] = dict(layer=l, **{f"{s:+d}": round(share([run("test", l, e, s, src(s))]), 3) for s in STEPS}); mid = range(B.V) if B.ring else range(1, B.V - 1)
        for way in ("from", "to"):
            J = [(v, s, v if way == "from" else (v - s) % B.V if B.ring else v - s) for v in mid for s in (1, 3)]; J = [(v, s, a) for v, s, a in J if a in src(s)]; R[kind][f"{way} a missing value"] = round(share([run("test", l, make(kind, l, v), s, [a]) for v, s, a in J]), 3); R[kind][f"{way}, full"] = round(share([run("test", l, e, s, [a]) for v, s, a in J]), 3)
        print(f"  {kind:15s} L{l:<2d} " + "  ".join(f"{s:+d}: {R[kind][f'{s:+d}']:5.2f}" for s in STEPS) + "  | left out, from {} (full {}), to {} (full {})".format(*(R[kind][k] for k in ("from a missing value", "from, full", "to a missing value", "to, full"))), flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); d = f"{HERE}/results/selective/{short(a.model)}"; os.makedirs(d, exist_ok=True); O = dict(model=a.model, chosen_on="validation sentences, steps +1 and +2", numbers="test sentences")
    for c in a.concepts.split(","): O[c] = go(lab, c); json.dump(O, open(f"{d}/move.json", "w"), indent=1)
