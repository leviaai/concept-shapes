"""Does the answer of the final run hang on the judge's ruler? (CPU, after the final run; nothing is chosen here.)
    python -m causal.rescale MODEL      -> results/causal/rescale_<model>.json

Ratings and targets go through the same rising function, then the primary contrast is computed again:
  as rated   |   stars: for quality, Nano's scale bent so that it is straight in the stars that customers gave (results/behave/human_labels.json)   |   ends wide, ends narrow: two bends for all concepts
and with other losses: squared error, a hit within 1 and within 2, and without the texts that the judge calls empty. A conclusion that turns with the ruler is none"""
import json, os, sys
import numpy as np
from behave.analyse import boot, paired
from behave.fit import level
from behave.items import HERE
from behave.run import rated, short


def main(model):
    F = json.load(open(f"{HERE}/behave/frozen_{short(model)}.json")); R = rated(model, "final"); a, b = F["feedback"], F["open"]; H = json.load(open(f"{HERE}/results/behave/human_labels.json"))["quality"]["mean_by_label"]; x, y = [0., *H.values(), 9.], [0., *np.linspace(.5, 8.5, len(H)), 9.]; star = lambda v: float(np.interp(v, x, y)); same = lambda v: float(v)
    rulers = {"as rated": lambda c: same, "stars (quality alone)": lambda c: star if c == "quality" else same, "ends wide": lambda c: lambda v: 4.5 + 4.5 * np.sign(v - 4.5) * abs((v - 4.5) / 4.5) ** 1.6, "ends narrow": lambda c: lambda v: 4.5 + 4.5 * np.sign(v - 4.5) * abs((v - 4.5) / 4.5) ** .6}
    diff = lambda r, g: None if r["y"] is None else abs(g(level(r["y"])) - g(r["target"])); O = dict(model=model, split="final", what=f"`{a}` minus `{b}`", positive="feedback is worse", checks={})
    for n, g in rulers.items(): O["checks"]["error, " + n] = boot(paired(R, a, b, lambda r: diff(r, g(r["concept"]))))
    O["checks"]["squared error"] = boot(paired(R, a, b, lambda r: None if r["y"] is None else diff(r, same) ** 2)); O["checks"]["texts with evidence alone"] = boot(paired(R, a, b, lambda r: None if r["y"] is None or r["y"] < 0 else diff(r, same)))
    for t in (1, 2): O["checks"][f"miss by more than {t}"] = boot(paired(R, a, b, lambda r: None if r["y"] is None else float(r["y"] < 0 or diff(r, same) > t)))
    for k, v in O["checks"].items(): print(f"{k:32s} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p {v['p']:.3f}")
    os.makedirs(f"{HERE}/results/causal", exist_ok=True); json.dump(O, open(f"{HERE}/results/causal/rescale_{short(model)}.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
