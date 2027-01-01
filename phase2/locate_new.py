"""The confirmation set for P4 and P7: other names, other layouts, written and frozen before the result of the second reading was seen. To be run ONCE for each model, with the rule and layer chosen on the development layouts.
    python -m phase2.locate_new            -> data/phase2/locate_confirm.json, entry in phase2/manifest.json
    python -m phase2.locate_new ask MODEL  -> results/selective-phase2/<model>/owner_asked.json: after the confirmation run, exploratory. Does the model itself know whose feeling it is? "Who was sad? Answer with the name only." A ceiling for every rule that reads its states"""
import hashlib, json, random, sys
from shapes.record import HERE
from .emotion import folder, words

SHE, HE = ("Alma", "Greta", "Ida", "Olga", "Tessa", "Vera"), ("Bruno", "Hugo", "Ivan", "Karl", "Noah", "Theo"); ALL = SHE + HE


def texts(n=80, seed=2027):
    W, c, out = words(); V = [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1]; g = random.Random(seed); R = []; add = lambda layout, who, *P: R.append(dict(layout=layout, who=who, pieces=list(P)))
    for i in range(n):
        (a, b, d), (x, y, z) = g.sample(ALL, 3), g.sample(V, 3); s, h = g.choice(SHE), g.choice(HE)
        add("in brackets", (a, b, d)[i % 3], f"Three people were in the room: {a} (", [x, a], f"), {b} (", [y, b], f") and {d} (", [z, d], ").")
        add("seen by the other", (a, b)[i % 2], f"{a}, whom {b} had never seen so", [x, a], f", left the room. {b} stayed behind and was still", [y, b], " an hour later.")
        add("play", (a, b)[i % 2], f"{a}: I have to say that I am", [x, a], f". And you?\n{b}: Me? I feel", [y, b], ", to be honest.\n(They look at the sea.)")
        add("told by the other", (a, b)[i % 2], f"{a} says that {b} is", [x, b], f". {b}, on the other hand, says that {a} is", [y, a], ".")
        add("not he but she", (a, b)[i % 2], f"It was not {a} but {b} who was", [x, b], f" after the match. {a} was", [y, a], ".")
        o = ((s, "she", "her"), (h, "he", "him")) if i % 4 < 2 else ((h, "he", "him"), (s, "she", "her")); add("greeting", o[i % 2][0], f"{o[0][0]} greeted {o[1][0]} at the harbour. While {o[0][1]} was", [x, o[0][0]], f", {o[1][1]} looked", [y, o[1][0]], ".")
        add("name at the end", (a, b)[i % 2], "As", [x, a], f" as on the first day, and humming a tune, in came {a}. As", [y, b], f" as on the day before, and without a word, out went {b}.")
        N = g.sample(ALL, 5); F = g.sample(V, 5); P = []
        for p, f, t in zip(N, F, g.sample(("took the early ferry,", "had lost the map and was", "paid for the coffee. All day long,", "knew the way and seemed", "had brought a tent and was", "kept the tickets and looked"), 5)): P += [f"{p} {t}" + (f" {p} was" if t.endswith("long,") else " and was" if t.endswith("ferry,") else ""), [f, p], ". "]
        add("group of five", N[i % 5], *P)
        for j in range(3):
            (a, b, d), (x, y) = g.sample(ALL, 3), g.sample(V, 2); T = [((f"{a}: I am", [x, a], f".\n{b}: And I feel", [y, b], "."), (f"{a}: I am", [x, a], f".\n{d}: Pass me the salt, please.\n{b}: I feel", [y, b], ".")), ((f"{a} says that {b} is", [x, b], ". Nobody else was there."), (f"{d} says that {b} is", [x, b], f" and that {a} is", [y, a], ".")), (("As", [x, a], f" as ever, in came {a}. {b} was", [y, b], "."), (f"{d} held the door. As", [x, a], f" as ever, in came {a}. {b} was", [y, b], "."))][j]
            add("nobody of that name", d, *T[0]); add("named, without a feeling", d, *T[1])
    return R


def asked(model):
    from shapes.steer import Lab
    from .whole import go, texts as scenes
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); O = dict(model=model)
    W, c, out = words(); sets = {**{k: json.load(open(f"{HERE}/data/phase2/{k}.json")) for k in ("locate_test", "locate_confirm")}, "whole": scenes(320, 2, ALL, [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1])}
    for which, R in sets.items():
        X, K = [], []
        for i, r in enumerate(R):
            t = "".join(p if isinstance(p, str) else " " + p[0] for p in r["pieces"]).strip()
            for p in r["pieces"]:
                if not isinstance(p, str): X.append(E(f"{lab.head}{t}\n\nIn this text, who is described as \"{p[0]}\"? Answer with the name only.{lab.end}")); K.append((r["layout"], p[1], i))
        A = go(lab, X, n=6, size=192); T = {}; [T.setdefault(l, []).append((a.split() or [""])[0].strip(".,!*\"") == o) for a, (l, o, _) in zip(A, K)]; B = {}; [B.setdefault((l, i), []).append((a.split() or [""])[0].strip(".,!*\"") == o) for a, (l, o, i) in zip(A, K)]; O[which] = {l: dict(words=round(sum(v) / len(v), 3), all_of_a_text=round(sum(all(x) for (k, _), x in B.items() if k == l) / sum(k == l for k, _ in B), 3)) for l, v in T.items()}; print(which, O[which], flush=True)
    json.dump(O, open(f"{folder(model)}/owner_asked.json", "w"), indent=1)


if __name__ == "__main__" and len(sys.argv) > 2: asked(sys.argv[2])
elif __name__ == "__main__":
    R = texts(); s = json.dumps(R, ensure_ascii=False); open(f"{HERE}/data/phase2/locate_confirm.json", "w").write(s); p = f"{HERE}/phase2/manifest.json"; M = json.load(open(p)); M["locate_confirm"] = dict(sha256=hashlib.sha256(s.encode()).hexdigest(), items=len(R), layouts=sorted({r["layout"] for r in R}), made_by="phase2.locate_new.texts(80, 2027)"); json.dump(M, open(p, "w"), indent=1); print(M["locate_confirm"]); [print(r["layout"], "|", r["who"], "|", "".join(q if isinstance(q, str) else f" [{q[0]}:{q[1]}]" for q in r["pieces"])) for r in R[:14]]
