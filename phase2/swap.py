"""P16: whose feeling is it, blind to the NAMES. The misses of P13 give a person both feelings of a text or none: a bias for one of the names, the same at every word.
    python -m phase2.swap MODEL      -> results/selective-phase2/<model>/swap.json
For a rival b: d(word) = score(named) - score(b), as in phase2.locate. The same text is read again with the two names exchanged, behind the same two requests: d'(word). What hangs on the names is the same in both, what hangs on who is said to feel it changes its sign:  open if d - d' > 0 for every rival.
low: the word detector with the threshold that one in a thousand ordinary tokens passes, without the half-way rule ("fine", "loved", "blessed" were missed)
All texts here have been seen: exploratory"""
import json, re, sys
import numpy as np, torch
from selective.ability import last
from shapes.follow import solve
from shapes.quality import wiki
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from .emotion import folder, words
from .locate import build, lessons, others, read
from .locate_new import ALL
from .whole import WORD, Finder, texts


def exchange(r, a, b):
    to = {a: b, b: a}; f = lambda s: re.sub(rf"\b({a}|{b})\b", lambda m: to[m.group()], s); return dict(r, pieces=[f(p) if isinstance(p, str) else [p[0], to.get(p[1], p[1])] for p in r["pieces"]])


def low(lab, V):
    """the same detector, threshold by ordinary tokens alone"""
    S = lessons(720, 3, NAMES, V); B = [build(lab, r, r["who"], True) for r in S]; z = last(lab, [x for x, _, _ in B], grab=(WORD,), size=96); yes = torch.cat([h[list(P), 0] for h, (_, P, _) in zip(z, B)]).double(); rest = torch.cat([h[[p for p in range(s, len(h)) if p not in P], 0] for h, (_, P, s) in zip(z, B)]); plain = torch.cat([h[1:, 0] for h in last(lab, wiki(lab.tok, 64, 40), grab=(WORD,))]); Z = [build(lab, r, r["who"], True) for r in others(360, 6, NAMES)]; adj = torch.cat([h[s:, 0] for h, (_, _, s) in zip(last(lab, [x for x, _, _ in Z], grab=(WORD,), size=96), Z)]); rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(0))[:14000].cuda()]; no = torch.cat([plain, rest, adj]).double(); f, _ = solve(torch.cat([yes, no]), torch.cat([torch.ones(len(yes)), -torch.ones(len(no))]).double().cuda()[:, None], .01); t = f(no)[:, 0].quantile(.999); return lambda h: f(h.double())[:, 0] > t


class Blind(Finder):
    def score(self, h): return sum(h[:, j].double() @ w for j, w in self.F.items())

    def both(self, R):
        """-> for every text: start, places, what the plain rule opens, what the blind one opens"""
        L = read(self.lab, R, self.mood, True, WORD); K = [(i, b) for i, (r, q) in enumerate(zip(R, L)) if q["at"] for b in q["rivals"]]; Z = dict(zip(K, read(self.lab, [exchange(R[i], R[i]["who"], b) for i, b in K], self.mood, True, WORD))); out = []
        for i, (r, q) in enumerate(zip(R, L)):
            if not q["at"] or not q["rivals"]: out.append((q, [], [])); continue
            w = r["who"]; D = {b: self.score(q["h"][w]) - self.score(q["h"][b]) for b in q["rivals"]}; X = {}
            for b in D: z = Z[i, b]; ok = len(z["at"]) == len(q["at"]) and b in z["h"]; X[b] = D[b] - (self.score(z["h"][w]) - self.score(z["h"][b])) if ok else D[b]
            pick = lambda d: [p for p, t in zip(q["at"], (torch.stack(list(d.values())).min(0).values > 0).tolist()) if t]; out.append((q, pick(D), pick(X)))
        return out


def main(model):
    lab = Lab(model); W, c, o = words(); V = [w for w, v, x in zip(W, c, o) if not x and abs(v[0]) > 1]; N = [w for w, v, x in zip(W, c, o) if x and abs(v[0]) > 1]; B = Blind(lab, V); O = dict(model=model); sets = {"whole": texts(320, 2, ALL, N), "locate_confirm": json.load(open(f"{HERE}/data/phase2/locate_confirm.json"))[::2]}
    for det in ("half-way", "low"):
        if det == "low": B.mood = low(lab, V)
        for name, R in sets.items():
            T = {"one reading of the names": {}, "names exchanged": {}}; seen, extra = [], []
            for r, (q, a, b) in zip(R, B.both(R)):
                t = {p for p, w in q["P"].items() if w == r["who"]}; seen += [p in q["at"] for p in q["P"]]; extra.append(len(set(q["at"]) - set(q["P"])))
                for k, z in zip(T, (a, b)): T[k].setdefault(r["layout"] if t else "no target: " + (r["layout"] if name != "whole" else "any"), []).append((set(z) == t, bool(set(z) - t)))
            O[f"{name}, {det}"] = dict(words_found=round(float(np.mean(seen)), 4), extra_per_text=round(float(np.mean(extra)), 4)); print(name, det, O[f"{name}, {det}"], flush=True)
            for k, t in T.items(): pos = [v for l, v in t.items() if not l.startswith("no target")]; neg = [v for l, v in t.items() if l.startswith("no target")]; O[f"{name}, {det}"][k] = dict(right_with_a_target=round(float(np.mean([x[0] for v in pos for x in v])), 4), false_opens_without=round(float(np.mean([x[1] for v in neg for x in v])), 4), layouts={l: round(float(np.mean([x[0] for x in v])), 3) for l, v in t.items()}); print("  ", k, O[f"{name}, {det}"][k], flush=True)
    json.dump(O, open(f"{folder(model)}/swap.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
