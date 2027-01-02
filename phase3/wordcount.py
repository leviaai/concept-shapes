"""A second ruler without a judge: words of feeling, and words of a wish, in the named person's own sentences. The lists were fixed on the texts of Y6 (motive) before those of Y10, Y8 and Y9 were written.
    python -m phase3.wordcount MODEL NAME      -> results/phase3/<model>/<name>_words.json"""
import json, re, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short
from .oracle import over_events

NEG = re.compile(r"\b(disappoint|sad|devastat|heartbroken|defeat|frustrat|upset|regret|uneas|anxi|worr|resign|let down|distress|dismay|reluctan|unhapp|sorrow|griev|grief|loss)\w*", re.I)
POS = re.compile(r"\b(happ|joy|relie|excit|proud|pride|elat|thrill|content|satisf|delight|accomplish|pleased|glad|triumph|grateful)\w*", re.I)
WISH = re.compile(r"\b(want|hop(ed|ing)|dream|longed|wish|eager|against (his|her|their) (will|wish)|reluctan|unwilling|desperate)\w*", re.I)


def own(t): a, b = t["names"]; return " ".join(x for x in re.split(r"(?<=[.!?])\s+|, while |; |Meanwhile,", t["text"]) if a in x and b not in x) or t["text"]


def main(model, name):
    T = json.load(open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json")); R = {}; O = {}
    for t in T: x = own(t); R.setdefault(t["kind"], {})[t["i"]] = (len(POS.findall(x)) - len(NEG.findall(x)), bool(WISH.search(x)))
    B = {t["i"]: t for t in T if t["kind"] == "none|"}; I = sorted(B); well, e = (np.array([B[i][k] for i in I]) for k in ("well", "k")); v = {c: np.array([r[i][0] for i in I], float) for c, r in R.items()}; w = {c: round(float(np.mean([r[i][1] for i in I])), 2) for c, r in R.items()}; f = lambda d, i: .5 * (d[i][well[i] == 1].mean() - d[i][well[i] == 0].mean()); ref = v["visible|for"] - v["visible|against"]
    for a in [c[:-4] for c in R if c.endswith("|for")]: d = v[f"{a}|for"] - v[f"{a}|against"]; O[a] = dict(I=over_events(lambda i: f(d, i), e), share=over_events(lambda i: f(d, i) / f(ref, i), e), wish_words=(w[f"{a}|for"], w[f"{a}|against"])); print(f"{a:28s}", O[a], flush=True)
    O["wish words, no edit"] = w["none|"]; print("wish words, no edit", w["none|"]); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/{name}_words.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
