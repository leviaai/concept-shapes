"""The question of the brief, from the saved cells of Y1: the source is edited, T tokens are written, then the source is made clean again. How much of the whole change is left?
    python -m phase3.retention MODEL...
  keep all     what was written stays, with the memory it made under the edit        words | c|w
  words only   its memory is rebuilt under the clean source (P9 "source, rebuilt")   words | c|c
  swap in      the other way round: clean until T, then the edited source            clean words | w|c"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from .memory import CUTS, share

for m in sys.argv[1:]:
    O = {}
    for task in ("again", "continue"):
        try: Z = np.load(f"{HERE}/results/phase3/{short(m)}/memory_{task}.npz")
        except FileNotFoundError: continue
        for T in CUTS:
            ok = (Z["c length"] >= T) & (Z["w length"] >= T); v = lambda h, c: np.where(ok, Z[f"{h} {T} {c} cloze a"] * Z["way"], np.nan); o = v("c", "c|c"); ref = v("w", "w|w") - o; O[f"{task} {T}"] = r = dict(points=round(float(np.nanmean(ref)), 2), keep_all=share(v("w", "c|w") - o, ref), words_only=share(v("w", "c|c") - o, ref), memory_adds=share(v("w", "c|w") - v("w", "c|c"), ref), swap_in=share(v("c", "w|c") - o, ref)); print(short(m), task, T, r)
    json.dump(O, open(f"{HERE}/results/phase3/{short(m)}/retention.json", "w"), indent=1)
