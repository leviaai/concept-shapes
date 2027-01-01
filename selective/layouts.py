"""S9: whose mood? The gate of S2 and S7 in texts that are laid out differently. In the sums of S8 it opened for the named person in 97 % when that person came first and in 0 % when second, with other sentences in between.
    python -m selective.layouts MODEL       -> results/selective/<model>/layouts.json
lessons  near: single sentences (who.people) and four stories, the two moods close together (as in S7);  spread: the same number of texts, half of them with zero to three other sentences between the two people, other names than in the tests
tests    sums (S8; where the weakness was seen), and two layouts looked at by nobody before this run: `diary` (sentences of its own, the mood late in the sentence) and `three` (three people, one named)
both right: open at the named person's mood and at no other;  ranked: among the mood words the named person's has the highest score;  absent: the request names nobody in the text, opens anyway
compared (added after the first run had shown that the order is right and the fixed threshold is not): open where a mood word's score beats the best of the OTHER mood words by more than 1, half the distance between "named" and "not named" in the lessons; nothing is tuned. `letter` is a fourth layout, new for this rule"""
import json, random, sys
import torch
from shapes.steer import NAMES, Lab
from .implied import folder
from .maths import gate
from .story import MOODS, make
from .who import people, states

FILL = ("{} lives near the station.", "{} has a brown dog.", "{} works at the post office.", "{} ordered soup and bread.", "{} arrived at 8.15.", "{} speaks three languages.", "{} keeps the blue umbrella.", "{} paid 12 euros.", "It rained all morning.", "The bus was late."); SAY = ("{} is", "{} was", "{} felt", "{} looked", "Today {} seems", "At noon {} was")
DIARY = ("When the post came at ten, {} opened the door and was", "Later that week {} wrote two letters, and everyone could see that {} was"); LETTER = ("Dear all, {}, who arrived first, was", "Nobody had expected that {} would be"); THREE = "{} repaired the fence and felt"; LAYERS = (11, 13, 15, 17, 19, 21, 23)


def spread(E, head, n, seed, names, absent=.2):
    g = random.Random(seed); R = []
    for _ in range(n):
        a, b, c = g.sample(names, 3); gone = g.random() < absent; who = c if gone else g.choice((a, b)); x = E(f"{head}Only what is said about {who} may be changed.\n\n"); P = []
        for p in (a, b):
            for s in g.sample(FILL, g.randint(0, 2)): x = x + E(s.format(p) + " ")
            x = x + E(g.choice(SAY).format(p)) + E(" " + g.choice(MOODS)); P.append(len(x) - 1); x = x + E(g.choice((". ", " all day. ", ".\n")))
            for s in g.sample(FILL, g.randint(0, 2)): x = x + E(s.format(p) + " ")
        R.append(dict(x=x, value=P, y=[1. if p == who else -1. for p in (a, b)], gone=gone))
    return R


def tests(E, head, n, seed, names, kind):
    g = random.Random(seed); R = []
    for i in range(n):
        *N, c = g.sample(names, 4); N = N[:3 if kind == "three" else 2]; gone = i % 6 == 5; who = c if gone else N[i % len(N)]; x = E(f"{head}Only what is said about {who} may be changed.\n\n"); P = []
        for j, p in enumerate(N): x = x + E((THREE if kind == "three" else (LETTER if kind == "letter" else DIARY)[j]).replace("{}", p)) + E(" " + g.choice(MOODS)); P.append(len(x) - 1); x = x + E(". " if kind == "three" else " after the long drive, as the neighbours told us. " if kind == "letter" else " about the news. ")
        R.append(dict(x=x, value=P, y=[1. if p == who else -1. for p in N], gone=gone))
    return R


def compared(s):
    """s [texts, mood words] -> by how much each score beats the best of the others"""
    t = s.topk(2, 1).values; return torch.where(s == t[:, :1], s - t[:, 1:], s - t[:, :1])


def main(model):
    from .ability import sums
    lab = Lab(model); E = lab.enc = lambda s: lab.tok.encode(s, add_special_tokens=False); T = {"sums": [dict(x=r["x"], value=r["value"], y=[1. if k == r["j"] else -1. for k in (0, 1)], gone=False) for r in sums(lab, E)], **{k: tests(E, lab.head, 240, 21, NAMES[7:], k) for k in ("diary", "three", "letter")}}
    P1 = people(lab, E, 600, 1, NAMES[:7], (0, 1), ("month", "mood")); S = [dict(r, y=[2 * v - 1 for v in r["y"]]) for r in make(lab, E, 192, 48, 11, NAMES[:7])]; W = spread(E, lab.head, 420, 31, NAMES[:7]); L = {"near": P1 + S, "spread": P1[:300] + S[:120] + W}; O = dict(model=model, lessons={k: len(v) for k, v in L.items()}, tests={k: len(v) for k, v in T.items()})
    st = lambda R: states(lab, [r["x"] for r in R], [r["value"] for r in R], LAYERS); H = {k: st(v) for k, v in T.items()}; y = lambda R: torch.tensor([r["y"] for r in R], dtype=torch.float64, device=0)
    for name, R in L.items():
        h = st(R)
        for j, l in enumerate(LAYERS):
            w, b = gate(h[:, :, j].flatten(0, 1), y(R).flatten())
            for t, Q in T.items():
                s = H[t][:, :, j].double() @ w + b; z = y(Q); o = s > 0; gone = torch.tensor([r["gone"] for r in Q], device=0); ok = (o == (z > 0)).all(1)[~gone].double(); r = dict(both_right=round(float(ok.mean()), 3), by_place=[round(float(ok[(z[~gone].argmax(1) == k)].mean()), 2) for k in range(z.shape[1])], ranked=round(float((s.argmax(1) == z.argmax(1))[~gone].double().mean()), 3)); c = compared(s) > 1; r["compared"] = round(float((c == (z > 0)).all(1)[~gone].double().mean()), 3); gone.any() and r.update(absent_opens=round(float(o[gone].any(1).double().mean()), 3), absent_opens_compared=round(float(c[gone].any(1).double().mean()), 3)); O.setdefault(t, {}).setdefault(name, {})[f"layer {l}"] = r
    for t in T:
        for name in L: print(f"{t:6s} {name:7s}", " | ".join(f"L{l} {r['both_right']:.2f} compared {r['compared']:.2f}" + (f" absent {r['absent_opens']:.2f}, {r['absent_opens_compared']:.2f}" if "absent_opens" in r else "") for l in LAYERS for r in [O[t][name][f"layer {l}"]]), flush=True)
    json.dump(O, open(f"{folder(model, 'results')}/layouts.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
