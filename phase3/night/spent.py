"""Where are the nats spent? Every written token is sorted by the clause it stands in: about A, about B, about both or neither; and feeling words apart (words of the count lists of phase3.wordcount).
    python -m phase3.night.spent MODEL NAME"""
import json, re, sys
import numpy as np
from transformers import AutoTokenizer
from shapes.record import HERE
from phase2.emotion import short
from ..wordcount import NEG, POS


def main(model, name):
    tok = AutoTokenizer.from_pretrained(model); D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; N = np.load(D + "_nats.npz"); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); O = {}
    for a in [c for c in N.files if c != "control|" and not c.startswith("visible")]:
        K = N[a].astype(float); S = {}; C = {}; off = 0; per = np.zeros(K.shape[2])
        for i, r in enumerate(F["rows"]):
            for j in range(K.shape[1]):
                t = F["texts"][a][i][j]; e = tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"][:K.shape[2]]; cut = [m.end() for m in re.finditer(r"[.!?]\s+|, while |; |Meanwhile, |, and (?=[A-Z])", t)]; who = []; u = 0
                for z in cut + [len(t)]: x = t[u:z]; w = ("A" if r["a"] in x else "") + ("B" if r["b"] in x else ""); who.append((z, w or (who[-1][1] if who else "-"))); u = z
                feel = [m.span() for p in (NEG, POS) for m in p.finditer(t)]
                for q, (s, z) in enumerate(e):
                    c = next(w for y, w in who if s < y or y == len(t)); c = {"A": "A", "B": "B"}.get(c, "both or neither"); c = c + (", feeling word" if any(s < y and z > x for x, y in feel) else ""); S[c] = S.get(c, 0) + K[i, j, q]; C[c] = C.get(c, 0) + 1
                per += K[i, j]
        tot = K.sum(); O[a] = dict(nats=round(tot / K.shape[0] / K.shape[1], 2), share={c: round(S[c] / tot, 2) for c in sorted(S)}, per_token={c: round(S[c] / C[c], 4) for c in sorted(S)}, by_tenth=[round(float(x.sum() / tot), 2) for x in np.array_split(per, 8)]); print(f"{a:18s}", O[a], flush=True)
    json.dump(O, open(D + "_spent.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
