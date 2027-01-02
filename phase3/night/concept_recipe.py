"""N35: the recipe (no ratings, no gradients) for other concepts, heads found for each concept by itself. Donors: the sentence that states it against its opposite, in the place of the motive, on 192 bank stories.
    python -m phase3.night.concept_recipe MODEL OUT CONCEPT[,CONCEPT] [HEADS]      -> entries "CONCEPT, recipe" in OUT_concept_directions.pt"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .recipe import build


def main(model, out, names, n="16"):
    from . import configs
    from .directions import means
    from .engine import Model
    b = Model(model); F = f"{HERE}/data/phase3/{short(model)}/night/{out}_concept_directions.pt"; T = torch.load(F); O = {}
    for c in names.split(","):
        R = configs.n3p(b)["rows"]; hi, lo = configs.STATED[c]
        for r in R:
            for q, x in (("good", hi), ("bad", lo)): r["pieces"][q] = [(g, " " + x.replace("{A}", r["a"]) if g == "motive" else t) for g, t in r["pieces"]["none"]]
        _, _, each = means(b, R); D, h, a = build(each.float(), np.array([r["k"] for r in R]), int(n), each.shape[2]); T[f"{c}, recipe"] = dict(D=D); O[c] = dict(heads=h, agreement=np.round(a.numpy(), 2).tolist()); print(c, O[c], flush=True)
    torch.save(T, F); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_concept_recipe.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
