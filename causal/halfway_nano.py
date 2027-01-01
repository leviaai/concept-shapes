"""causal/halfway.py inside Mistral 5 Nano: is an edit taught single steps, run several times, as good there as one taught the asked-for step itself? No judge: Nano's own answers about the sentence are the measure.
    python -m causal.halfway_nano [--concepts ...]      -> results/causal/halfway_Mistral-5-Nano.json     (the card has to be free; 63 GB of RAM)

The edits `vector`, `scaled`, `steps` and `own` of halfway.py, behind blocks 4 and 10 (10 and 25 % of the depth, where edits worked before). All settings run as edited copies in one pass. Chosen on validation sentences (steps +1, +2), numbers from test sentences."""
import argparse, json, os, time
import numpy as np, torch
from shapes.nano_edit import NanoLab
from shapes.record import HERE
from shapes.steer import TASK
from .halfway import STEPS, Parts, maker

KNOBS = dict(vector=(1, 2, 4), scaled=(4, 11), steps=(4, 11), own=(4, 11)); BLOCKS = (4, 10); OUT = f"{HERE}/results/causal/halfway_Mistral-5-Nano.json"


def go(lab, name):
    B = Parts(lab, name); info = {}; make = maker(B.H, B.V, B.c, info); src = lambda s: [v for v in range(B.V) if B.ring or 0 <= v + s < B.V]; job = lambda part, l, e, s: ([p for p in B.D[part][0] if p[3] in src(s)], l, lambda h, v: e(h, s), False); T = []
    for kind, K in KNOBS.items():
        for l in lab.blocks:
            for k in K:
                try: T.append((kind, l, k, make(kind, l, k)))
                except ValueError as x: info[f"{kind} L{l} {k}"] = str(x)
    L = lab.many([job("val", l, e, s) for _, l, _, e in T for s in (1, 2)]); best = {}
    for i, t in enumerate(T):
        v = np.mean([B.score_step("val", L[2 * i + j].cuda(), src(s), s) for j, s in enumerate((1, 2))])
        if t[0] not in best or v > best[t[0]][0]: best[t[0]] = (v, t)
    none = lambda h, s: h; C = [t for _, t in best.values()] + [("nothing", lab.blocks[0], 0, none)]; L = lab.many([job("test", l, e, s) for _, l, _, e in C for s in STEPS]); R = dict(maps=info)
    for i, (kind, l, k, _) in enumerate(C): R[kind] = dict(layer=l, knob=k, **{f"{s:+d}": round(B.score_step("test", L[len(STEPS) * i + j].cuda(), src(s), s), 3) for j, s in enumerate(STEPS)}); print(f"{name:12s} {kind:7s} L{l:<2d} {k!s:3s} " + "  ".join(f"{s:+d}: {R[kind][f'{s:+d}']:5.2f}" for s in STEPS), flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); N = a.concepts.split(","); t = time.time(); lab = NanoLab(BLOCKS); os.makedirs(os.path.dirname(OUT), exist_ok=True)
    O = dict(model="Mistral-5-Nano", chosen_on="validation sentences, steps +1 and +2", numbers="test sentences"); lab.load([p for c in N for part, n in (("fit", 30), ("val", 3), ("test", 16)) for p in lab.prompts(c, part, n)])
    for c in N: O[c] = go(lab, c); json.dump(O, open(OUT, "w"), indent=1); torch.cuda.empty_cache(); print(f"{time.time() - t:.0f} s", flush=True)
