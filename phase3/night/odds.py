"""Where an edit loses facts: cells where the asked feeling fits the event (happens/+, does not/-) against cells at odds (happens/-, does not/+), each against the unedited texts of the same stories.
    python -m phase3.night.odds MODEL OUT NAME[,NAME]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from .verdict import boot, pooled


def main(model, out, names):
    R, X, G, H, N = pooled(model, names.split(",")); e = np.array([r["k"] for r in R]); w = np.array([bool(r["well"]) for r in R]); ok = lambda a: (G[a][:, :, 2] == 0).mean(1); z = ok("none|"); O = {}
    for a in dict.fromkeys(c[:-2] for c in G if c.endswith("|+")):
        p, m = ok(a + "|+") - z, ok(a + "|-") - z; fit, odds = np.where(w, p, m), np.where(w, m, p); O[a] = dict(fitting=boot(lambda i: fit[i].mean(), e), at_odds=boot(lambda i: odds[i].mean(), e), difference=boot(lambda i: (odds - fit)[i].mean(), e)); print(f"{a:36s} facts against unedited, points: fitting {[round(100 * v, 1) for v in O[a]['fitting'][:3]]} at odds {[round(100 * v, 1) for v in O[a]['at_odds'][:3]]} difference {[round(100 * v, 1) for v in O[a]['difference'][:3]]}")
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_odds.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
