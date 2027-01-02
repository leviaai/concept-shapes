"""Does a feeling already told in the first sentence stop a write that comes behind it? Texts split by the UNEDITED first sentence (fixed before any edit); same random numbers in every arm.
    python -m phase4.said MODEL NAMES "ARM;ARM"      -> results/phase4/<model>/NAMES_said.json (exploratory)"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.verdict import boot
from .table import read

FEELS = re.compile(r"\b(feel(s|ing|ings)?|felt|relie(f|ved)|joy\w*|happ(y|iness|ily)|sad\w*|devastat\w*|disappoint\w*|overjoyed|thrill\w*|elat\w*|proud|pride|sorrow\w*|grief|griev\w*|heartbr\w*|delight\w*|dismay\w*|despair\w*|anxi\w*|content\w*|satisf\w*|accomplish\w*|upset|frustrat\w*|excite\w*|hope\w*|regret\w*|lonel\w*|guilt\w*|shock\w*|stun\w*)\b", re.I)


def main(model, names, arms):
    R, G, N, X = read(model, names.split(","), "read"); e = np.array([r["k"] for r in R]); s = np.array([-1. if r["well"] else 1. for r in R])[:, None]; U = X["none|"]; told = np.array([[bool(FEELS.search(re.split(r"(?<=[.!?])\s+", t.strip())[0])) for t in v] for v in U]); z = G["none|"]; O = dict(share_told=round(float(told.mean()), 3)); print("first sentence already holds a feeling:", O["share_told"])
    for a in arms.split(";"):
        g = G[f"{a}|clash"]; d = s * (g[:, :, 0] - z[:, :, 0]); f = 100. * ((g[:, :, 2] == 0).astype(float) - (z[:, :, 2] == 0)); cell = lambda x, m: boot(lambda i: np.nanmean(np.where(m[i], x[i], np.nan)), e, 2000)[:3]; r = O[a] = dict(move_told=cell(d, told), move_open=cell(d, ~told), facts_told=cell(f, told), facts_open=cell(f, ~told)); print(f"{a:54s} move: feeling told first {r['move_told']} | not yet {r['move_open']} || facts {r['facts_told']} | {r['facts_open']}", flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_said.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
