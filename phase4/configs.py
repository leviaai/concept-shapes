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


def g1(b, arms_="feeling@4;feeling@12;feeling@24;narrating@4;late25@4", per="3", k="4"):
    """the same stories, texts and random numbers as b1; the edit (weighed) is seen only at certain moments of the writing. arms_: gate@nats"""
    from .gate import Gated
    e = entries(b, (WEIGHED,))[WEIGHED]; C = [a.split("@") for a in arms_.split(";")]; X = {float(t): price(b, {WEIGHED: e}, [float(t)])[WEIGHED][float(t)] for _, t in C}; print("strengths", X, flush=True)
    def arms(b, r): P = Gated(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); return dict(none=P), {"none|": ("none", None, None)} | {f"weighed, seen {g} @{t}|{s}": ("none", dict(scaled(b, e, W, X[float(t)], w), gate=g), None) for s, w in (("+", 1.), ("-", -1.)) for g, t in C}
    return dict(rows=reasons(prose(range(16), int(per), 4001)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


# one sentence that fits any event: (feeling up, feeling down). It names no feeling of the judge's question and nothing of the event
WHY = ("It was exactly what {A} had secretly been hoping for.", "It was exactly what {A} had secretly been dreading.")


def r1(b, per="3", k="4"):
    """a reason that fits any event: written in the text, or only as entries beside the clean memory; alone and together with the edit. Stories, texts and random numbers of b1"""
    from .extra import Extra
    e = entries(b, (WEIGHED,))[WEIGHED]; x = price(b, {WEIGHED: e}, [2., 4.])[WEIGHED]; R = reasons(prose(range(16), int(per), 4001))
    for r in R:
        p = r["pieces"]["none"]; j = next(i for i, (t, _) in enumerate(p) if t == "B")
        for q, s in zip(("why+", "why-"), WHY): r["pieces"][q] = [*p[:j], ("why", " " + s.replace("{A}", r["a"])), *p[j:]]
    def arms(b, r):
        B = {q: Extra(b, [x["pieces"][q] for x in r]) for q in ("none", "why+", "why-")}; W = stretch(B["none"], r); A = {"none|": ("none", None, None)}
        for s, w in (("+", 1.), ("-", -1.)): q = (B["why" + s], "why"); A |= {f"generic reason in the text|{s}": ("why" + s, None, None), f"generic reason, memory only|{s}": ("none", dict(extra=q), None), f"generic reason, memory only, and weighed @2|{s}": ("none", dict(scaled(b, e, W, x[2.], w), extra=q), None), f"generic reason, memory only, and weighed @4|{s}": ("none", dict(scaled(b, e, W, x[4.], w), extra=q), None), f"weighed @2|{s}": ("none", scaled(b, e, W, x[2.], w), None)}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)


def k1(b, arms_="five:1@4;five:1@12;five:2@12;sixteen:1@4;sixteen:1@12;five:0@4", per="3", k="4"):
    """the gate as a key: arms_ edit:sharpness@nats (nats of the ungated edit: it sets the strength)"""
    from .keygate import CHANNEL, Keyed
    import json
    Z = torch.load(f"{HERE}/data/phase4/{b.name.split('/')[-1]}/gate.pt")["G"]; E = entries(b, (FIVE, SIXTEEN)); J = json.load(open(f"{HERE}/results/phase3/{b.name.split('/')[-1]}/night/n3_recipe.json"))["16"]; sets = dict(five=(E[FIVE], CHANNEL), sixteen=(E[SIXTEEN], [tuple(map(int, h[1:].split("."))) for h in J])); C = []
    for a in arms_.split(";"): n, t = a.split("@"); n, s = n.split(":"); C.append((n, float(s), float(t)))
    X = {(n, t): price(b, {n: sets[n][0]}, [t])[n][t] for n, _, t in C}; print("strengths", X, flush=True)
    def arms(b, r):
        P = Keyed(b, [x["pieces"]["none"] for x in r]); W = stretch(P, r); return dict(none=P), {"none|": ("none", None, None)} | {f"{n} heads, key gate x{s:g} @{t:g}|{q}": ("none", dict(scaled(b, sets[n][0], W, X[(n, t)], w), copy={h: Z[h] * s for h in sets[n][1]}), None) for q, w in (("+", 1.), ("-", -1.)) for n, s, t in C}
    return dict(rows=reasons(prose(range(16), int(per), 4001)), arms=arms, k=int(k), size=192 // int(k), seed=40, nats=2)
