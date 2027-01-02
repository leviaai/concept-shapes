"""A ruler without any model: the mean valence, as rated by people (Warriner, Kuperman, Brysbaert 2013), of the words in the clauses about A (about B). Words of the story's own event are the same in all arms.
    python -m phase3.night.lexicon MODEL NAME      -> results/.../NAME_lexicon.json"""
import csv, json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events

W = {r["Word"].lower(): float(r["V.Mean.Sum"]) - 5 for r in csv.DictReader(open(f"{HERE}/data/norms/warriner.csv"))}
FORMS = (("", ""), ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("s", ""), ("es", ""), ("ness", ""), ("ly", ""), ("ment", ""), ("ied", "y"), ("iness", "y"), ("ily", "y"))


def value(w):
    for a, z in FORMS:
        if w.endswith(a) and len(w) - len(a) > 2 and w[:len(w) - len(a)] + z in W: return W[w[:len(w) - len(a)] + z]


def clauses(t, a, b): X = re.split(r"(?<=[.!?])\s+|, while |; |Meanwhile,|, and (?=[A-Z])", t); return " ".join(x for x in X if a in x and not (b and b in x)) or t


def tone(t, a, b): v = [x for w in re.findall(r"[a-z']+", clauses(t, a, b).lower()) if (x := value(w)) is not None and abs(x) > 1]; return float(np.mean(v)) if v else np.nan


def main(model, name):
    F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; e = np.array([r["k"] for r in R]); m = {a: np.array([np.nanmean([tone(t, R[i]["a"], R[i].get("b")) for t in s] + [np.nan] * 0) if any(s) else np.nan for i, s in enumerate(v)]) for a, v in X.items()}; O = {}; arms = list(dict.fromkeys(c[:-2] for c in X if c.endswith("|+"))); ref = m["visible|+"] - m["visible|-"] if "visible" in arms else None
    for a in arms:
        d = m[f"{a}|+"] - m[f"{a}|-"]; O[a] = dict(swing=over_events(lambda i: np.nanmean(d[i]), e)); ref is not None and O[a].update(share=over_events(lambda i: np.nanmean(d[i]) / np.nanmean(ref[i]), e)); print(f"{a:36s}", O[a], flush=True)
    from ..wordcount import WISH
    w = {a: float(np.mean([bool(WISH.search(clauses(t, R[i]["a"], R[i].get("b")))) for i, v in enumerate(X[a]) for t in v])) for a in X}; O["wishes put into the text (part of the texts with a word of wanting about A)"] = {a: round(v, 3) for a, v in w.items()}; print("words of wanting: no edit", round(w["none|"], 3), {a: (round(w[a + "|+"], 2), round(w[a + "|-"], 2)) for a in arms}, flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name}_lexicon.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
