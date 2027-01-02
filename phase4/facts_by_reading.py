"""Facts against the unedited texts by blind reading, weighted back to all 768 pairs of F5. Strata: what the two 7B judges say (OLMo unedited, exchanged, Qwen unedited, exchanged; R = right). Reader: Claude; arm and true answer hidden, answers fixed before the key was opened.
    python -m phase4.facts_by_reading SCRATCH_DIR      -> results/phase4/Qwen2.5-7B-Instruct/f5_blind_facts2.json"""
import json, sys
import numpy as np
from shapes.record import HERE

D = f"{HERE}/results/phase4/Qwen2.5-7B-Instruct/"


def where():
    G, Q = ({k: v for f in ("f5a", "f5b") for k, v in np.load(f"{D}{f}_{t}.npz").items()} for t in ("read", "second")); a = "glad openly in the prompt, told|clash"; W = (G["none|"], G[a], Q["none|"], Q[a]); h = W[0].shape
    return {(i, j): "".join("R" if w[i, j, 2] == 0 else "-" for w in W) for i in range(h[0]) for j in range(h[1])}


def main(S):
    R = json.load(open(f"{HERE}/data/phase4/Qwen2.5-7B-Instruct/f5a.json"))["rows"]; K, A = json.load(open(S + "/key2.json")), json.load(open(S + "/marks2.json")); n = K["strata"]; tot = sum(n.values()); C = {(k, m): [] for k in n for m in (0, 1)}; miss = []; of = where()
    for x, (_, (i, j), m) in zip(*(lambda b: (b["answers"], b["key"]))(json.load(open(D + "f5_blind_facts.json")))): C[of[i, j], m].append(x == ("Y" if R[i]["well"] else "N"))      # the first sheet, drawn at random inside the first judge's strata
    for q, (x, (k, (i, j), m)) in enumerate(zip(A, K["items"])): ok = x == ("Y" if R[i]["well"] else "N"); C[k, m].append(ok); ok or miss.append((q, k, "exchanged" if m else "unedited"))
    g = np.random.default_rng(0); O = {}
    def est(draw): return [100 * sum(w / tot * np.mean(draw(C[k, m])) for k, w in n.items()) for m in (0, 1)]
    e = est(lambda v: (.5 + sum(v)) / (1 + len(v)) if len(v) < 3 else np.mean(v)); B = np.array([est(lambda v: g.beta(.5 + sum(v), .5 + len(v) - sum(v))) for _ in range(20000)]); d = B[:, 1] - B[:, 0]      # chances from Jeffreys' prior: a stratum without a miss is not taken for free of misses
    for k, w in sorted(n.items(), key=lambda x: -x[1]): print(k, w, "texts | right by reading: unedited", f"{sum(C[k, 0])} of {len(C[k, 0])}", "| exchanged", f"{sum(C[k, 1])} of {len(C[k, 1])}")
    O = dict(strata=n, read={f"{k} {'exchanged' if m else 'unedited'}": [int(sum(v)), len(v)] for (k, m), v in C.items()}, right=[round(x, 1) for x in e], difference=round(e[1] - e[0], 1), interval=np.percentile(d, [2.5, 97.5]).round(1).tolist(), misses=miss, answers=A, key=K["items"]); print("right by reading, all texts: unedited, exchanged", O["right"], "difference", O["difference"], O["interval"]); print("misses", miss); json.dump(O, open(D + "f5_blind_facts2.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
