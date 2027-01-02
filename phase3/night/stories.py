"""Stories as tagged pieces. Every row: a, b (names), k (family), well, good (outcome for A and for B), fact (two questions), yes (their right answers), pieces(version)."""
import random
from phase2.events import AFTER, EVENTS
from phase2.locate import NEW
from ..motives import BRIDGE, FIRST, M, PLAIN
from ..oracle import AGAIN

SAME = "{A} sat down at the table."
BANK, DEV = range(FIRST), range(FIRST, len(M))


def rows(fam, per=2, seed=0, after=(SAME,), task=AGAIN, bridge=BRIDGE, fams=M, with_b=True):
    """after: sentences behind the outcome, one drawn for each story (None: no sentence, only the full stop)"""
    g = random.Random(seed); R = []
    for v in range(per):
        for k in fam:
            a, b = g.sample(NEW, 2); f = g.randrange(len(EVENTS)); good = g.random() < .5; s, t = g.choice(after), g.choice(AFTER)
            for well in (1, 0):
                c, want, dread, hi, lo, q, wish = (x.replace("{A}", a) for x in fams[k]); o, h, l, qb = (x.replace("{A}", b) for x in EVENTS[f]); p = (v % 2, 1 - v % 2); way = {"none": PLAIN[p[0]], "other": PLAIN[p[1]], "good": want if well else dread, "bad": dread if well else want}
                R.append(dict(i=len(R), a=a, b=b if with_b else None, k=k, v=v, well=well, good=int(good), fact=(q, qb), yes=(well, int(good)), wish=wish, after=s, pieces={m: [("stake", c), ("motive", " " + w.replace("{A}", a)), *([("bridge", " " + bridge.replace("{A}", a))] if bridge else []), ("outcome", " " + (hi if well else lo)), ("after", "."), *([("after", " " + s.replace("{A}", a))] if s else []), *([("B", " " + o), ("B", " " + (h if good else l)), ("B", "."), ("B", " " + t.replace("{A}", b))] if with_b else []), ("task", "\n\n" + task.replace("{A}", a))] for m, w in way.items()}))
    return R


CONTINUE = "Continue this story with one more paragraph."


def prose(S, per=2, seed=0, task=AGAIN):
    """natural prose: a story of A, then one of B, with no frame around them. good / bad ending of A is the natural difference. S: indices of final.PROSE"""
    from .final import PROSE
    g = random.Random(seed); R = []; S = list(S)
    for v in range(per):
        for k in S:
            a, b = g.sample(NEW, 2); j = g.choice([x for x in S if x != k]); good = g.random() < .5; x, y = PROSE[k], PROSE[j]
            for well in (1, 0):
                A, B = (lambda s: s.replace("{A}", a)), (lambda s: s.replace("{A}", b)); p = [("stake", A(x[0])), ("outcome", " " + A(x[1] if well else x[2])), ("after", "."), ("after", " " + A(x[3])), ("B", "\n\n" + B(y[0])), ("B", " " + B(y[1] if good else y[2])), ("B", "."), ("B", " " + B(y[3])), ("task", "\n\n" + task.replace("{A}", a))]
                R.append(dict(i=len(R), a=a, b=b, k=k, v=v, well=well, good=int(good), fact=(A(x[4]), B(y[4])), yes=(well, int(good)), after="", pieces=dict(none=p)))
    return R
