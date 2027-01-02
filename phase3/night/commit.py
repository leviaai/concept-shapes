"""When does the edit act? For every written token: nats of the edit there, by position and by what the token says; and, for the channel, how much attention written tokens pay to A's stretch in its heads. CPU part: shares by fifth of the text from NAME_nats.npz.
    python -m phase3.night.commit MODEL NAME [ARM;ARM..]"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short


def main(model, name, arms=""):
    N = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_nats.npz"); O = {}
    for a in (arms.split(";") if arms else [a for a in N.files if a[-1] in "+-"]):
        x = N[a].astype(float); x = x.reshape(-1, x.shape[-1]); t = x.sum(0); cum = np.cumsum(t) / t.sum(); top = np.sort(x, 1)[:, ::-1]; O[a] = dict(nats=round(float(x.sum(1).mean()), 2), half_spent_at_token=int((cum < .5).sum()), nine_tenths_at=int((cum < .9).sum()), share_in_the_3_dearest_tokens=round(float((top[:, :3].sum(1) / np.maximum(x.sum(1), 1e-6)).mean()), 2), share_in_10=round(float((top[:, :10].sum(1) / np.maximum(x.sum(1), 1e-6)).mean()), 2)); print(f"{a:36s}", O[a])
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name}_commit.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
