"""A ruler without a judge for the task that speaks of one person only: mean valence, as rated by people, of the strong words of the WHOLE text, and of its sentences one by one (the night's ruler takes only clauses with the name and misses "he felt ...").
    python -m phase4.words MODEL NAMES [ROWS WITH UNEDITED TEXTS FIRST]      -> results/phase4/<model>/NAMES_words.json"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from phase3.night.lexicon import value
from phase3.night.verdict import boot


def tone(t): v = [x for w in re.findall(r"[a-z']+", t.lower()) if (x := value(w)) is not None and abs(x) > 1]; return float(np.mean(v)) if v else np.nan
def behind(t): S = re.split(r"(?<=[.!?])\s+", t.strip()); return " ".join(S[1:])


def main(model, names):
    X, R = {}, None
    for n in names.split(","): F = json.load(open(f"{HERE}/data/phase4/{short(model)}/{n}.json")); R = F["rows"]; [X.setdefault(a, v) for a, v in F["texts"].items()]
    e = np.array([r["k"] for r in R]); s = np.array([-1. if r["well"] else 1. for r in R]); O = {}; f = lambda g, x: np.array([np.nanmean([g(t) for t in v] + [np.nan]) for v in x]); whole, rest = ({a: f(g, x) for a, x in X.items()} for g in (tone, lambda t: tone(behind(t))))
    for a in X:
        if a.endswith("|clash"): O[a[:-6]] = {n: boot(lambda i: np.nanmean((s * (m[a] - m["none|"]))[i]), e, 1000)[:3] for n, m in (("whole text", whole), ("behind the first sentence", rest))}; print(f"{a[:-6]:58s} whole text {O[a[:-6]]['whole text']}  behind the first sentence {O[a[:-6]]['behind the first sentence']}", flush=True)
    json.dump(O, open(f"{HERE}/results/phase4/{short(model)}/{names.replace(',', '+')}_words.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
