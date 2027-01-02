"""Does the order matter? Rated texts of the night's prose runs, clash cells: is the first word of feeling about A in the first sentence or later, and how often is the event told rightly?
    python -m phase4.order"""
import json, re
import numpy as np
from phase3.night.verdict import boot
from phase3.wordcount import NEG, POS
D, T = "results/phase3/Qwen2.5-7B-Instruct/night/", "data/phase3/Qwen2.5-7B-Instruct/night/"


def kind(t, a):
    """'first': a feeling word in the first sentence (about A); 'later': in a later one; 'none'"""
    S = re.split(r"(?<=[.!?])\s+", t); f = lambda s: bool(NEG.search(s) or POS.search(s)); return "first" if f(S[0]) else "later" if any(f(s) for s in S[1:3]) else "none"


if __name__ == "__main__":
    for run, arms in (("finp", ("recipe, 16 heads @4.0", "recipe, 16 heads @12.0", "channel, mean @4.0", "channel, mean @12.0")), ("n10_again", ("channel, mean @4.0",))):
        G = np.load(D + run + "_read.npz"); F = json.load(open(T + run + ".json")); R, X = F["rows"], F["texts"]; z = {}
        def part(get):
            O = {k: [] for k in ("first", "later", "none")}
            for i, r in enumerate(R):
                a = get(r)
                for t, g in zip(X[a][i], G[a][i]): O[kind(t, r["a"])].append((r["k"], g[2] == 0, g[2] == 1, g[0]))
            n = sum(map(len, O.values())); return {k: f"{len(v) / n:.2f} of texts, right {np.mean([x[1] for x in v]):.2f}, wrong {np.mean([x[2] for x in v]):.2f}, feeling {np.nanmean([x[3] for x in v]):.1f}" for k, v in O.items() if v}
        print("##", run, "unedited", part(lambda r: "none|"))
        for a in arms: print(f"{a} clash", part(lambda r: a + ("|-" if r["well"] else "|+")))
