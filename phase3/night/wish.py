"""N6c: wish against mood. Swing of "yes, A wanted the event" where the event happens and where it does not; the wish is the part that turns with the event, a mood or a habit of saying yes the part that does not.
    python -m phase3.night.wish MODEL NAME"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events


def main(model, name):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G = np.load(D + "_read.npz"); R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; e, w = (np.array([r[q] for r in R]) for q in ("k", "well")); m = {a: np.nanmean(G[a][:, :, 0], 1) for a in G.files}; O = dict(no_edit=dict(happens=round(float(np.nanmean(m["none|"][w == 1])), 2), does_not=round(float(np.nanmean(m["none|"][w == 0])), 2), not_clear=round(float(np.mean(abs(G["none|"][:, :, 0]) < .2)), 2))); print("no edit", O["no_edit"])
    inter = lambda s, i: (np.nanmean(s[i][w[i] == 1]) - np.nanmean(s[i][w[i] == 0])) / 2; both = lambda s, i: (np.nanmean(s[i][w[i] == 1]) + np.nanmean(s[i][w[i] == 0])) / 2; ref = m["visible|+"] - m["visible|-"]
    for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+")): s = m[a + "|+"] - m[a + "|-"]; O[a] = dict(turns_with_event=over_events(lambda i: inter(s, i), e), does_not_turn=over_events(lambda i: both(s, i), e), happens=over_events(lambda i: np.nanmean(s[i][w[i] == 1]), e), does_not=over_events(lambda i: np.nanmean(s[i][w[i] == 0]), e), share=over_events(lambda i: inter(s, i) / inter(ref, i), e)); print(f"{a:28s}", O[a], flush=True)
    json.dump(O, open(D + "_wish.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
