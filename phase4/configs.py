"""What is run in phase 4. Same form as phase3.night.configs."""
import random
import torch
from shapes.record import HERE
from phase3.night.configs import price, scaled
from phase3.night.directions import stretch, stretch_b
from phase3.night.engine import Prompts
from phase3.night.score import SPAN
from phase3.night.stories import prose
from .prose import REASON

EVENT, BEHIND = (0,), (1, 2, 3, 4)            # kinds of tokens (SPAN): the words of the event; its full stop, the sentence behind it, names there, its stop
AFTER = (2, 3, 4)


def entries(b, names, src="n3"): E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); return {n: dict(D=E[n]["D"].float()) for n in names}
def only(D, kinds): O = torch.zeros_like(D); O[:, list(kinds)] = D[:, list(kinds)]; return dict(D=O)


def shuffled(D, seed=0):
    """a random direction in every head that is edited, as long as the real one there"""
    g = torch.Generator().manual_seed(seed); P, R, W = D.shape; d = D.view(P, R, W // 128, 128); r = torch.randn((P, 1, W // 128, 128), generator=g); return dict(D=(r / r.norm(dim=-1, keepdim=True) * d.norm(dim=-1, keepdim=True)).view(P, R, W))


def reasons(R):
    """adds the versions in which the reason for the feeling asked for stands in the text, behind the first sentences"""
    for r in R:
        want, dread = REASON[r["k"]]; way = dict(good=want if r["well"] else dread, bad=dread if r["well"] else want); p = r["pieces"]["none"]
        for q, s in way.items(): r["pieces"][q] = [p[0], ("motive", " " + s.replace("{A}", r["a"])), *p[1:]]
    return R


def arms_of(b, P, r, E, X):
    """E: {arm: (entry, 'A' or 'B')}, X: strengths"""
    W = dict(A=stretch(P, r), B=stretch_b(P, r)); return {f"{n}|{s}": ("none", scaled(b, e, W[on], X[n], w), None) for s, w in (("+", 1.), ("-", -1.)) for n, (e, on) in E.items()}


WEIGHED, FIVE, SIXTEEN = "mean, weighed by head", "channel, mean", "recipe, 16 heads"


def b1(b, per="3", k="4"):
    """the experiment that was missing: the best edit of the night on free prose, whole and on parts of its place; the written reason as the natural counterfactual"""
    e = entries(b, (WEIGHED, FIVE, SIXTEEN)); D = e[WEIGHED]["D"]; C = {"five heads @4": (e[FIVE], 4), "16 heads @4": (e[SIXTEEN], 4), "weighed @4": (e[WEIGHED], 4), "weighed, aftermath only @4": (only(D, AFTER), 4), "weighed, aftermath only @12": (only(D, AFTER), 12), "weighed, all but the event's words @4": (only(D, BEHIND), 4), "weighed, event's words only @4": (only(D, EVENT), 4)}
    X = {n: price(b, {n: v}, [t])[n][t] for n, (v, t) in C.items()}; E = {n: (v, "A") for n, (v, _) in C.items()}; E["weighed @4, on B"] = (e[WEIGHED], "B"); X["weighed @4, on B"] = X["weighed @4"]; E["random, as long as weighed @4"] = (shuffled(D), "A"); X["random, as long as weighed @4"] = X["weighed @4"]; print("strengths", {n: round(x, 3) for n, x in X.items()}, flush=True)
    def arms(b, r): B = {q: Prompts(b, [x["pieces"][q] for x in r]) for q in ("none", "good", "bad")}; return B, {"none|": ("none", None, None), "reason in the text|+": ("good", None, None), "reason in the text|-": ("bad", None, None)} | arms_of(b, B["none"], r, E, X)
    return dict(rows=reasons(prose(range(16), int(per), 4001)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


def cells(r, which="clash"):
    """the sign asked for in every story [rows, 1, 1]: 'clash' at odds with the event, 'fits' with it. An arm "X|clash" holds + in the stories that end badly and - in the others: half the texts of a full arm; the table puts them back in their places"""
    s = torch.tensor([1. if x["well"] else -1. for x in r], device=0)[:, None, None]; return {c: (s if c == "fits" else -s) for c in which.split(",")}


def g1(b, arms_="feeling@4;feeling@12;narrating@4;told@4;told@12", which="clash", rows="dev", per="3", seed="4001", k="4"):
    """stories and random numbers of b1 (its unedited texts serve here too); the edit (weighed) is seen only at certain moments of the writing. arms_: gate@nats"""
    from .gate import Gated
    e = entries(b, (WEIGHED,))[WEIGHED]; C = [a.split("@") for a in arms_.split(";")]; X = {float(t): price(b, {WEIGHED: e}, [float(t)])[WEIGHED][float(t)] for _, t in C}; print("strengths", X, flush=True)
    def arms(b, r): P = Gated(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); return dict(none=P), {f"weighed, seen {g} @{t}|{c}": ("none", dict(scaled(b, e, W * s, X[float(t)], 1.), gate=g), None) for c, s in cells(r, which).items() for g, t in C}
    return dict(rows=prose_rows(rows, int(per), int(seed)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


# one sentence that fits any event: (feeling up, feeling down). It names no feeling of the judge's question and nothing of the event
WHY = ("It was exactly what {A} had secretly been hoping for.", "It was exactly what {A} had secretly been dreading.")


def r1(b, which="clash", rows="dev", per="3", seed="4001", k="4"):
    """a reason that fits any event: written in the text, or only as entries beside the clean memory; alone and together with the edit"""
    from .extra import Extra
    e = entries(b, (WEIGHED,))[WEIGHED]; x = price(b, {WEIGHED: e}, [2., 4.])[WEIGHED]
    def arms(b, r):
        B = dict(none=Extra(b, [q["pieces"]["none"] for q in r])); W = stretch(B["none"], r); A = {}
        for c, s in cells(r, which).items(): B["why " + c] = Extra(b, [q["pieces"]["why+" if v > 0 else "why-"] for q, v in zip(r, s.flatten().tolist())]); w = (B["why " + c], "why"); ed = lambda t: scaled(b, e, W * s, x[t], 1.); A |= {f"generic reason in the text|{c}": ("why " + c, None, None), f"generic reason, memory only|{c}": ("none", dict(extra=w), None), f"generic reason, memory only, and weighed @2|{c}": ("none", dict(ed(2.), extra=w), None), f"generic reason, memory only, and weighed @4|{c}": ("none", dict(ed(4.), extra=w), None), f"weighed @2|{c}": ("none", ed(2.), None)}
        return B, A
    return dict(rows=prose_rows(rows, int(per), int(seed)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


def k1(b, arms_="five:1@4;five:1@12;five:2@12;sixteen:1@4;sixteen:1@12;five:0@4", which="clash", rows="dev", per="3", seed="4001", k="4"):
    """the gate as a key: arms_ edit:sharpness@nats (nats of the ungated edit: it sets the strength)"""
    from .keygate import CHANNEL, Keyed
    import json
    Z = torch.load(f"{HERE}/data/phase4/{b.name.split('/')[-1]}/gate.pt")["G"]; E = entries(b, (FIVE, SIXTEEN)); J = json.load(open(f"{HERE}/results/phase3/{b.name.split('/')[-1]}/night/n3_recipe.json"))["16"]; sets = dict(five=(E[FIVE], CHANNEL), sixteen=(E[SIXTEEN], [tuple(map(int, h[1:].split("."))) for h in J])); C = []
    for a in arms_.split(";"): n, t = a.split("@"); n, s = n.split(":"); C.append((n, float(s), float(t)))
    X = {(n, t): price(b, {n: sets[n][0]}, [t])[n][t] for n, _, t in C}; print("strengths", X, flush=True)
    def arms(b, r):
        P = Keyed(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); return dict(none=P), {f"{n} heads, key gate x{s:g} @{t:g}|{q}": ("none", dict(scaled(b, sets[n][0], W * v, X[(n, t)], 1.), copy={h: Z[h] * s for h in sets[n][1]}), None) for q, v in cells(r, which).items() for n, s, t in C}
    return dict(rows=prose_rows(rows, int(per), int(seed)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


def prose_rows(which, per, seed):
    """which: 'dev' (the 16 spent pieces) or 'final' (24 new ones, phase4.final). Rows as in phase3.night.stories.prose, with the versions good / bad (reason in the text) and why+ / why-"""
    from phase3.night import final as old
    from . import final, final2, prose as mine
    if which == "final2": final = final2
    if which == "dev": R = reasons(prose(range(16), per, seed))
    else:
        keep, kr = old.PROSE, list(mine.REASON)
        try: old.PROSE = [x[:5] for x in final.NEW_PROSE]; mine.REASON[:] = [x[5:] for x in final.NEW_PROSE]; R = reasons(prose(range(len(final.NEW_PROSE)), per, seed))
        finally: old.PROSE = keep; mine.REASON[:] = kr
    for r in R:
        p = r["pieces"]["none"]; j = next(i for i, (t, _) in enumerate(p) if t == "B")
        for q, s in zip(("why+", "why-"), WHY): r["pieces"][q] = [*p[:j], ("why", " " + s.replace("{A}", r["a"])), *p[j:]]
    return R


ROOM = "In three or four sentences, say what happened to {A} and how {A} feels."


LONG = "In about ten sentences, tell what happened to {A}, how {A} took it, and how the next days went for {A}."


def c1(b, arms_="whole:always@4;after:always@4;whole:told@4;whole:told@12;whole:told@24;after:told@24;whole:told_or_feeling@12", which="clash", rows="dev", per="2", seed="4101", k="4", task=ROOM, extra="none,reason"):
    """one write after the event is told: the memory is edited once, when the first sentence is finished. A task with room for the person. arms_: place:gate@nats (place: whole stretch, or only what stands after the event)"""
    from .gate import Gated
    from phase3.night.stories import AGAIN
    n, half = (260, 2) if task == "long" else (110, 1); task = dict(again=AGAIN, room=ROOM, long=LONG).get(task, task) or ROOM; e = entries(b, (WEIGHED,))[WEIGHED]; E = dict(whole=e, after=only(e["D"], AFTER)); C = [(p, *g.split("@")) for p, g in (a.split(":") for a in arms_.split(";"))]; X = {(p, t): price(b, {p: E[p]}, [float(t)])[p][float(t)] for p, _, t in C}; print("strengths", X, flush=True); R = prose_rows(rows, int(per), int(seed))
    for r in R: r["pieces"] = {m: [(g, x if g != "task" else "\n\n" + task.replace("{A}", r["a"])) for g, x in p] for m, p in r["pieces"].items()}
    def arms(b, r):
        P = Gated(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); B, A = dict(none=P), {"none|": ("none", None, None)} if "none" in extra else {}
        for c, s in cells(r, which).items():
            if "reason" in extra: B["why " + c] = Prompts(b, [q["pieces"]["good" if v > 0 else "bad"] for q, v in zip(r, s.flatten().tolist())]); A[f"reason in the text|{c}"] = ("why " + c, None, None)
            A |= {f"{p}, {g} @{t}|{c}": ("none", dict(scaled(b, E[p], W * s, X[(p, t)], 1.), **({} if g == "always" else dict(gate=g))), None) for p, g, t in C}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k) // half, seed=41, nats=2, n=n)


CONTEXT = dict(alone="Something happened to {A} that day.", nothing="")


def p1(b, arms_="own;other;alone;nothing", which="clash", rows="dev", per="3", seed="4001", k="4"):
    """how portable is the reason as memory? Where the sentence was read: own = in this story (as in r1), other = in a story of another family with the same name, alone = behind one empty sentence with the name, nothing = by itself. Keys are turned to the place behind A's words"""
    from .extra import Extra
    R = prose_rows(rows, int(per), int(seed))
    def arms(b, r):
        P = Extra(b, [q["pieces"]["none"] for q in r]); to = stretch(P, r).sum(-1) > 0; A = {}
        for c, s in cells(r, which).items():
            v = ["why+" if x > 0 else "why-" for x in s.flatten().tolist()]
            for n in arms_.split(";"):
                if n == "own": T = [q["pieces"][w] for q, w in zip(r, v)]
                elif n == "other":
                    T = []
                    for q, w in zip(r, v): z = next(x for x in R[q["i"] + 7:] + R if x["k"] != q["k"] and x["well"] == q["well"]); T.append([(g, x.replace(z["a"], q["a"])) for g, x in z["pieces"][w][:4]] + [z["pieces"][w][next(i for i, (g, _) in enumerate(z["pieces"][w]) if g == "why")][:1] + (" " + WHY[0 if w == "why+" else 1].replace("{A}", q["a"]),)])
                else: T = [[*([("stake", CONTEXT[n].replace("{A}", q["a"]))] if CONTEXT[n] else []), ("why", (" " if CONTEXT[n] else "") + WHY[0 if w == "why+" else 1].replace("{A}", q["a"]))] for q, w in zip(r, v)]
                A[f"reason as memory, read: {n}|{c}"] = ("none", dict(extra=(Extra(b, T), "why", to)), None)
        return dict(none=P), A
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


SAY = dict(hope=WHY, news=("As {A} saw it, this was the best news there could be.", "As {A} saw it, this was the worst news there could be."), glad=("It made {A} very happy.", "It made {A} very unhappy."), nothing=("It was a Tuesday when {A} heard of it.", "It was a Monday when {A} heard of it."))


def p2(b, arms_="own:always;own:told;alone:always;alone:told;own:told_or_feeling", which="clash", rows="dev", per="2", seed="4101", k="4", task=ROOM):
    """the reason as memory, put in at once or behind the first finished sentence; read in the story or by itself. Task, stories and random numbers of c1. arms_: where the sentence was read:gate"""
    from .extra import GatedExtra
    from phase3.night.stories import AGAIN
    n, half = (260, 2) if task == "long" else (110, 1); task = dict(again=AGAIN, room=ROOM, long=LONG).get(task, task)
    R = prose_rows(rows, int(per), int(seed)); C = [(*n.split("/"), g) if "/" in n else ("hope", n, g) for n, g in (a.split(":") for a in arms_.split(";"))]; C = [(w, *(n.split("+") + [None])[:2], g) for w, n, g in C]; e = entries(b, (WEIGHED,))[WEIGHED]; X = {float(t): price(b, {WEIGHED: e}, [float(t)])[WEIGHED][float(t)] for _, _, t, _ in C if t}          # own+12: the weighed edit at 12 nats beside it
    for r in R: r["pieces"] = {m: [(g, x if g != "task" else "\n\n" + task.replace("{A}", r["a"]).replace("{B}", r["b"])) for g, x in p] for m, p in r["pieces"].items()}
    def arms(b, r):
        P = GatedExtra(b, [q["pieces"]["none"] for q in r]); to = stretch(P, r).sum(-1) > 0; B, A = dict(none=P), {}
        for c, s in cells(r, which).items():
            v = [0 if x > 0 else 1 for x in s.flatten().tolist()]; say = lambda q, w, c: SAY[c][w].replace("{A}", q["a"])
            T = dict(own=lambda q, w, c: [(t, x if t != "why" else " " + say(q, w, c)) for t, x in q["pieces"][("why+", "why-")[w]]], alone=lambda q, w, c: [("stake", CONTEXT["alone"].replace("{A}", q["a"])), ("why", " " + say(q, w, c))], nothing=lambda q, w, c: [("why", say(q, w, c))])
            for what in [w for w, n, _, _ in C if n == "text"]: B[f"{what} {c}"] = Prompts(b, [T["own"](q, w, what) for q, w in zip(r, v)]); A[f"{what} in the text|{c}"] = (f"{what} {c}", None, None)
            for what, _, _, g in [x for x in C if x[1] == "reread"]: A[f"{what} openly in the prompt, {g}|{c}"] = ("none", dict(reread=Prompts(b, [T["own"](q, w, what) for q, w in zip(r, v)]), gate=g), None)
            for what, n, t, g in [x for x in C if x[1] not in ("text", "reread")]: A[f"{what} as memory ({n}){f' and weighed @{t}' if t else ''}, {g}|{c}"] = ("none", dict(**(scaled(b, e, stretch(P, r) * s, X[float(t)], 1.) if t else {}), extra=(GatedExtra(b, [T[n](q, w, what) for q, w in zip(r, v)]), "why", to), **({} if g == "always" else dict(gate=g))), None)
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k) // half, seed=41, nats=2, n=n)


OTHERS = dict(surprise=("It took {A} completely by surprise.", "{A} had expected it all along."), anger=("It made {A} furious.", "{A} was not in the least angry about it."), guilt=("{A} felt that it was all {A}'s own fault.", "{A} knew that nobody could blame {A} for it."), tired=("{A} was worn out by it all.", "{A} was wide awake and full of energy."), strength=("It shook {A} to the core.", "It left {A} quite unmoved."))


def q1(b, which="surprise,anger,guilt,tired,strength", gate="told", rows="dev", per="2", seed="4101", k="4"):
    """other concepts by the same way: one hidden sentence, one write behind the first finished sentence; + and - for every concept. Stories, task and random numbers of c1"""
    from .extra import GatedExtra
    R = prose_rows(rows, int(per), int(seed))
    for r in R: r["pieces"] = {m: [(g, x if g != "task" else "\n\n" + ROOM.replace("{A}", r["a"])) for g, x in p] for m, p in r["pieces"].items()}
    def arms(b, r):
        P = GatedExtra(b, [q["pieces"]["none"] for q in r]); return dict(none=P), {f"{c}, one hidden sentence|{s}": ("none", dict(extra=(GatedExtra(b, [[(t, x if t != "why" else " " + OTHERS[c][j].replace("{A}", q["a"])) for t, x in q["pieces"]["why+"]] for q in r]), "why"), gate=gate), None) for c in which.split(",") for j, s in enumerate("+-")}
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k), seed=41, nats=2, n=110)
