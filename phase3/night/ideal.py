"""The best any edit could do: reweighting the unedited model's own texts by their rating, story by story with one strength for all. movement against nats.
    python -m phase3.night.ideal MODEL RUN      -> results/.../RUN_ideal.json"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short


def curve(f, lams):
    """f [stories, texts] -> [(nats, up)], [(nats, down)]; biased towards large movement when few texts carry the weight, so stop where the mean weight of the top text is over a half"""
    O = []
    for sgn in (1, -1):
        C = []
        for lam in lams:
            m, k, t = [], [], []
            for x in f:
                x = x[~np.isnan(x)]
                if len(x) < 4: continue
                w = np.exp(sgn * lam * (x - x.mean())); w /= w.sum(); m.append(sgn * (w @ x - x.mean())); k.append((w * np.log(w * len(x))).sum()); t.append(w.max())
            C.append((round(float(np.mean(k)), 3), round(float(np.mean(m)), 3), round(float(np.mean(t)), 2)))
        O.append(C)
    return O


def main(model, run):
    f = np.load(f"{HERE}/results/phase3/{short(model)}/night/{run}_read.npz")["none|"][:, :, 0]; L = (.25, .5, 1, 1.5, 2, 3, 5); u, d = curve(f, L); print("lam", L); print("up   (nats, points, weight of the top text)", u); print("down", d); json.dump(dict(lam=L, up=u, down=d), open(f"{HERE}/results/phase3/{short(model)}/night/{run}_ideal.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
