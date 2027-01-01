"""P17: the model is asked, in a reading pass of its own, instead of a detector reading its states. The writing pass sees the text alone, as before.
    python -m phase2.asker MODEL      -> results/selective-phase2/<model>/asker.json          texts already seen: to choose the finder for the confirmation of P13b
who     the word detector marks the feeling words; for each: 'who is described as "sad"?'; open if the answer is the named person
word    no detector at all: 'which word says how Vera feels?'; the answer is looked up in the text
both    the words that either of them finds, `who` asked about each"""
import json, re, sys
import numpy as np
import torch
from selective.ability import last
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import folder, words
from .locate import build, whole
from .locate_new import ALL
from .whole import WORD, Finder, go, texts

WHO = 'In this text, who is described as "{}"? Answer with the name only.'; WHICH = "Which single word in this text says how {} feels? Copy that word. If the text does not say how {} feels, answer: none."


class Asker(Finder):
    def prepare(self, R):
        """plain text, its tokens behind the head (as the writing pass has them), and for every token its piece of the text"""
        E = lambda s: self.lab.tok.encode(s, add_special_tokens=False); self.E = E; out = []
        for r in R: t = [v for p in r["pieces"] for v in E(p if isinstance(p, str) else " " + p[0])]; out.append((t, [self.lab.tok.decode([v]) for v in t]))
        return out

    def detected(self, R, T):
        X = [build(self.lab, r, r["who"], True) for r in R]; out = []
        for (x, _, s), h, (t, _) in zip(X, last(self.lab, [x for x, _, _ in X], grab=(WORD,), size=96), T): out.append([p - s for p in whole(self.lab.tok, x, [p for p in (self.mood(h[1:, 0]).nonzero()[:, 0] + 1).tolist() if s <= p < s + len(t)])])
        return out

    def word(self, pieces, p):
        """the whole word that ends at token p"""
        a = p
        while a > 0 and not pieces[a].startswith((" ", "\n")): a -= 1
        return "".join(pieces[a:p + 1]).strip().strip('".,!?():')

    def places(self, pieces, w):
        """where the word w ends, every time it occurs"""
        t = "".join(pieces); ends = np.cumsum([len(s) for s in pieces]); return [int(np.searchsorted(ends, m.end())) for m in re.finditer(rf"\b{re.escape(w)}\b", t, re.I)] if w else []

    def ask(self, R, say): return [a.strip() for a in go(self.lab, [self.E(f"{self.lab.head}{''.join(p if isinstance(p, str) else ' ' + p[0] for p in r['pieces']).strip()}\n\n{q}{self.lab.end}") for r, q in zip(R, say)], n=8, size=160)]

    def all_ways(self, R):
        T = self.prepare(R); D = self.detected(R, T); first = lambda a: (re.findall(r"[A-Za-z]+", a) or [""])[0]; W = [first(a) for a in self.ask(R, [WHICH.format(r["who"], r["who"]) for r in R])]; A = [[] if w.lower() == "none" else self.places(t[1], w) for w, t in zip(W, T)]; U = [sorted({*d, *a}) for d, a in zip(D, A)]; K = [(i, p) for i, u in enumerate(U) for p in u]; who = [first(a) for a in self.ask([R[i] for i, _ in K], [WHO.format(self.word(T[i][1], p)) for i, p in K])]; yes = {k for k, a in zip(K, who) if a == R[k[0]]["who"]}
        return {"who": [[p for p in d if (i, p) in yes] for i, d in enumerate(D)], "word": A, "both": [[p for p in u if (i, p) in yes] for i, u in enumerate(U)]}


def main(model):
    lab = Lab(model); W, c, o = words(); V = [w for w, v, x in zip(W, c, o) if not x and abs(v[0]) > 1]; N = [w for w, v, x in zip(W, c, o) if x and abs(v[0]) > 1]; F = Asker(lab, V); O = dict(model=model); sets = {"whole": texts(320, 2, ALL, N), **{k: json.load(open(f"{HERE}/data/phase2/{k}.json"))[::3] for k in ("locate_confirm", "locate_test")}}
    for name, R in sets.items():
        Z = F.all_ways(R); O[name] = {}
        for way, z in Z.items():
            T = {}
            for r, f in zip(R, z): _, P, s = build(lab, r, r["who"]); t = [p - s for p, w in P.items() if w == r["who"]]; T.setdefault(("" if t else "no target: ") + r["layout"], []).append((f == t, bool(set(f) - set(t)), bool(set(t) - set(f))))
            pos, neg = ([x for l, v in T.items() if l.startswith("no target") == k for x in v] for k in (False, True)); O[name][way] = dict(right_with_a_target=round(float(np.mean([x[0] for x in pos])), 4), wrong_place=round(float(np.mean([x[1] for x in pos])), 4), missed=round(float(np.mean([x[2] for x in pos])), 4), false_opens_without=round(float(np.mean([x[1] for x in neg])), 4), layouts={l: round(float(np.mean([x[0] for x in v])), 2) for l, v in T.items()}); print(name, way, O[name][way], flush=True)
    json.dump(O, open(f"{folder(model)}/asker.json", "w"), indent=1)


if __name__ == "__main__":
    with torch.inference_mode(): main(sys.argv[1])
