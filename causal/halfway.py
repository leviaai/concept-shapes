"""A part of a step. Edits are fitted on steps of three values (January -> April, gloomy -> happy) and asked for a third, two thirds, the whole, and the way back.
    python -m causal.halfway MODEL      -> results/causal/halfway_<model>.json

  vector     a part of the mean displacement (its strength at the full step tuned on validation, then multiplied by the part)
  scaled     h + t (f(h) - h) for the fitted affine map f: a straight line between the two ends
  flow       the same map run for the time t: exp(t log f) (causal/maths.py), along the curve if there is one
  steps      a map fitted on steps of ONE value, run for the time 3 t: the order of the values is in the pairs, not only the two ends
  target     told where to go: h + curve(place + step) - curve(place), the curve through the mean states of the values, the place read from h (shapes/follow.py `along`)
  own        an affine map fitted on exactly the asked-for step: what supervision of that very step would give
Numbers: cyclic: share of answers that are the asked-for value, name and city kept. Scales: 1 - |answer - wanted| / |answer before - wanted|, summed over the sentences (1 = exact, 0 = nothing done, negative = worse), name and city kept.
Layer and rank are chosen on validation sentences by the mean over the two fractional steps, separately for each edit; the numbers are from test sentences."""
import argparse, json, os
import numpy as np, torch
from shapes.fields import fit
from shapes.follow import along
from shapes.record import HERE
from shapes.steer import TASK, Bench, Lab
from .maths import Flow

short = lambda m: m.split("/")[-1]; SPAN = 3; STEPS = (1, 2, 3, -3); KINDS = ("vector", "scaled", "flow", "steps", "target", "own")


class Parts(Bench):
    def score_step(self, part, lo, src, s):
        """like Bench.score, for the values in src moved by s values"""
        base = self.D[part][1]; S = torch.tensor(src, device=0); N = (S + s) % self.V; lo = lo.reshape(len(base), len(src), 3, -1); b = base[:, S]; ok = (lo[:, :, 1:].argmax(3) == b[:, :, 1:].argmax(3)).all(2); now, was, want = self.say(lo[:, :, 0]), self.say(b[:, :, 0]), self.say(base[:, N, 0])
        if self.ring: known = (was == S) & (want == N); return float(((now == N) & ok & known).sum() / known.sum())
        far = (was - want).abs(); gain = far - (now - want).abs(); return float(torch.where(ok, gain, torch.minimum(gain, torch.zeros_like(gain))).sum() / far.sum())

    def try_step(self, part, l, e, s):
        src = [v for v in range(self.V) if self.ring or 0 <= v + s < self.V]; P = [p for p in self.D[part][0] if p[3] in src]; return self.score_step(part, self.lab.run(P, l, lambda h, v: e(h)), src, s)


def maker(H, V, c, info):
    """H [sentences, values, layers, d]: the states to fit on -> f(kind, layer, knob) -> e(h, s): the edit for a step of s values"""
    wrap = lambda v, s: (v + s) % V if c.cyclic else v + s; src = lambda s: [v for v in range(V) if c.cyclic or 0 <= v + s < V]

    def clouds(l, s): a = src(s); return H[:, a, l].flatten(0, 1), H[:, [wrap(v, s) for v in a], l].flatten(0, 1)

    def make(kind, l, k):
        if kind == "vector": a, b = clouds(l, SPAN); d = (b - a).mean(0); return lambda h, s: h + k * s / SPAN * d.to(h)
        if kind == "scaled": f = fit(*clouds(l, SPAN), "affine", k); return lambda h, s: h + s / SPAN * (f(h) - h)
        if kind == "flow": F = Flow(fit(*clouds(l, SPAN), "affine", k)); info[f"flow L{l} rank {k}"] = dict(rotation_kept=F.part, error=F.error, angles=sorted(round(float(x), 2) for x in np.abs(np.angle(F.eig)))[-3:]); return lambda h, s: F(h, s / SPAN)
        if kind == "steps": F = Flow(fit(*clouds(l, 1), "affine", k)); info[f"steps L{l} rank {k}"] = dict(rotation_kept=F.part, error=F.error); return lambda h, s: F(h, float(s))
        if kind == "target": E = {s: along(c, H[:, :, l], range(V), s, *k) for s in STEPS}; return lambda h, s: E[s](h)
        E = {s: fit(*clouds(l, s), "affine", k) for s in STEPS}; return lambda h, s: E[s](h)
    return make


def go(lab, name):
    B = Parts(lab, name); c = B.c; R = {}; steps = STEPS; info = {}; make = maker(B.H, B.V, c, info)
    knobs = dict(vector=(.5, 1, 2, 4, 8), scaled=(4, 11), flow=(4, 11), steps=(4, 11), target=[(o, g) for o in ((1, 3) if c.cyclic else (1, 2)) for g in (1, 2, 4)], own=(4, 11))
    for kind in KINDS:
        T = []
        for l in B.layers[:3]:
            for k in knobs[kind]:
                try: e = make(kind, l, k)
                except ValueError as x: info[f"{kind} L{l} {k}"] = str(x); continue
                T.append((np.mean([B.try_step("val", l, lambda h: e(h, s), s) for s in (1, 2)]), l, k, e))
        if not T: R[kind] = dict(failed=True); print(name, kind, "no map", flush=True); continue
        v, l, k, e = max(T, key=lambda t: t[0]); R[kind] = dict(layer=l, knob=k, **{f"{s:+d}": round(B.try_step("test", l, lambda h: e(h, s), s), 3) for s in steps}); print(f"{name:12s} {kind:7s} L{l:<2d} {str(k):8s} " + "  ".join(f"{s:+d}: {R[kind][f'{s:+d}']:5.2f}" for s in steps), flush=True)
    R["maps"] = info; return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); os.makedirs(f"{HERE}/results/causal", exist_ok=True); O = dict(model=a.model, fitted_on="steps of three values", chosen_on="validation sentences, steps +1 and +2", numbers="test sentences")
    for n in a.concepts.split(","): O[n] = go(lab, n); json.dump(O, open(f"{HERE}/results/causal/halfway_{short(a.model)}.json", "w"), indent=1)
