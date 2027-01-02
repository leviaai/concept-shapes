"""Positive control of N14: do the log-odds of the statement follow the feeling the model writes, story by story? Several frames, no gradient.
    python -m phase3.night.readout MODEL"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from . import configs
from .engine import Model, Prompts
from .score import tokens

ASK = "\n\nHow does {A} feel about this? Answer with one sentence."
FRAMES = {"statement behind the retelling task (N14)": ("", "{A} is {w} about it."), "feels, behind the retelling task": ("", "{A} feels {w}."), "first word behind a name": ("", "{A} was {w}"), "asked directly": (ASK, "{A} is {w} about it."), "asked directly, feels": (ASK, "{A} feels {w}.")}


def main(model):
    from .cloze import WORDS
    b = Model(model); R = configs.n3p(b)["rows"];  G = np.load(f"{HERE}/results/phase3/{short(model)}/night/n3p_read.npz")["none|"][:, :, 0]; lv = np.nanmean(G, 1); V = np.load(f"{HERE}/results/phase3/{short(model)}/night/n3v_read.npz"); O = {}
    for n, (ask, fr) in FRAMES.items():
        L = {}
        for q in ("none", "good", "bad"):
            o = np.zeros(len(R))
            for at in range(0, len(R), 24):               # the prompt is read once; the eight statements stand side by side behind it
                r = R[at:at + 24]; P = Prompts(b, [[(g, s if g != "task" or not ask else ask.replace("{A}", x["a"])) for g, s in x["pieces"][q]] for x in r]); S = [(w, s) for p in WORDS for w, s in zip(p, (1, -1))]; Y = tokens(b, [fr.format(A=x["a"], w=w) for x in r for w, _ in S]); h = P.states(None, Y)
                with torch.inference_mode(): l = (b.m.lm_head(h).float().log_softmax(-1).gather(2, Y[..., None])[..., 0] * P.alive(Y)).sum(1).view(len(r), len(S)).cpu().numpy()
                o[at:at + len(r)] = l @ np.array([s for _, s in S]) / len(WORDS)
            L[q] = o
        d = L["good"] - L["bad"]; w = np.nanmean(V["visible|+"][:, :, 0], 1) - np.nanmean(V["visible|-"][:, :, 0], 1); k = ~np.isnan(lv + w); O[n] = dict(with_level=round(float(np.corrcoef(L["none"][k], lv[k])[0, 1]), 2), happens=round(float(np.mean(L["none"][[r["well"] == 1 for r in R]])), 2), does_not=round(float(np.mean(L["none"][[r["well"] == 0 for r in R]])), 2), moved_by_the_open_motive=round(float(d.mean()), 2), stories_right=round(float((d > 0).mean()), 2), swing_with_the_writing=round(float(np.corrcoef(d[k], w[k])[0, 1]), 2)); print(f"{n:44s}", O[n], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/n14_readout.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
