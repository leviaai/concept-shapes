"""Old numbers under stricter rules (the card).    python -m behave.audit MODEL -> results/behave/<model>/audit.json
  never met   the detector of idea.py against sentences about a concept that had no part in its layer, penalty, examples or threshold"""
import json, sys
import torch
from shapes import idea as I
from shapes.quality import wiki
from shapes.record import HERE
from shapes.steer import Lab
from .run import folder, short


@torch.inference_mode()
def main(model):
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in I.DEPTH}); W = [t[:32] for t in wiki(lab.tok, 300, 200)]; old = json.load(open(f"{HERE}/results/idea_{short(model)}.json")); O = {}
    for c in [c for c in old if "foreign" in old[c]]:
        S = I.Sentences(lab, c, W); M = I.run(lab, S.X, grab=L)[0]; O[c] = {o: dict(I.never_met(S, M, L, o), before=old[c]["foreign"]["unmet"][o]["unmet"]) for o in sorted(set(S.of) - {""})}; print(c, {o: (round(v["before"], 3), round(v["opens"], 3), v["layer"]) for o, v in O[c].items()}, flush=True)
    a = [v for c in O.values() for v in c.values()]; O["mean"] = dict(before=sum(v["before"] for v in a) / len(a), strict=sum(v["opens"] for v in a) / len(a), own_sentences=sum(v["own_sentences"] for v in a) / len(a), cases=len(a)); print(O["mean"]); json.dump(O, open(f"{folder(model, 'results')}/audit.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
