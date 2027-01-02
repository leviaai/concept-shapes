"""What is run. Every config: rows, arms(model, rows of a batch) -> ({version: Prompts}, {arm: (version, edit, push)}), k texts per story."""
import numpy as np, torch
from shapes.record import HERE
from .engine import Prompts
from .stories import BANK, DEV, SAME, rows

OLD = f"{HERE}/data/phase3/Qwen2.5-7B-Instruct/feeling_block.pt"


def versions(b, r, which=("none", "other", "good", "bad")): return {q: Prompts(b, [x["pieces"][q] for x in r]) for q in which}


def eight(B):
    """the 8 tokens of Y11, each a role of its own: [rows, columns, 8]"""
    t = B.at(("after",)); assert (t.sum(1) == 8).all(); j = (t.int().cumsum(1) - 1).clamp(min=0); return torch.nn.functional.one_hot(j, 8).float() * t[..., None]


def natural(): return {"none|": ("none", None, None), "control|": ("other", None, None), "visible|+": ("good", None, None), "visible|-": ("bad", None, None)}


def n2(b):
    """the block of Y11 on dev stories, 8 texts each: three ways of writing it, and the classical one-layer edit at several strengths"""
    Z = torch.load(OLD); V, S = Z["kv"].float().cuda(), Z["states"].float().cuda()
    def arms(b, r):
        B = versions(b, r); W = eight(B["none"]); A = natural()
        for s, w in (("+", 1.), ("-", -1.)):
            A |= {f"{m} x{x}|{s}": ("none", dict(D=V, W=W * w * x, mode=m), None) for m, x in (("clean", 2), ("add", 2), ("late", 2), ("late", 4))} | {f"one layer x{x}|{s}": ("none", dict(S=S, SW=W * w * x, layer=15), None) for x in (4, 8)}
        return B, A
    return dict(rows=rows(DEV, 2, 201), arms=arms, k=8, seed=2)


def n3p(b):
    """what the unedited model writes: 192 bank stories, twelve different sentences behind the outcome or none, 16 texts each"""
    from .final import AFTER_FIT
    return dict(rows=rows(BANK, 4, 301, (*AFTER_FIT, None)), arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=16, seed=3, nats=0)


def n3v(b):
    """the same stories with the motive standing in the text, 8 texts each"""
    from .final import AFTER_FIT
    return dict(rows=rows(BANK, 4, 301, (*AFTER_FIT, None)), arms=lambda b, r: (versions(b, r, ("none", "good", "bad")), {"visible|+": ("good", None, None), "visible|-": ("bad", None, None)}), k=8, seed=4, nats=0)


def moved(P, Q, on):
    """entries of version Q of the prompts at the places `on` of version P: the stretch is the same tokens, further left or right"""
    K = Q.record(); O = {}; a, z = on.int().argmax(1), on.sum(1); tags = ("outcome", "after"); oq = Q.at(tags)
    for p, v in K.items():
        o = torch.zeros(P.n, P.w, v.shape[-1], device=0, dtype=v.dtype)
        for i in range(P.n): j = int(oq[i].int().argmax()); n = int(z[i]); o[i, a[i]:a[i] + n] = v[i, j:j + n]
        O[p] = o
    return O


def scaled(b, e, W, x, sign, mode="late"):
    """an entry of directions.pt as an edit: strength x, sign"""
    if "D" in e: return dict(D=e["D"].float().cuda(), W=W * sign * x, mode=mode)
    return dict(S=e["S"].float().cuda(), SW=W * sign * x, layer=e["layer"])


def price(b, E, nats, mode="late", R=None, kinds=None):
    """strength at which each edit costs so many nats a text (mean of both signs), measured on texts of the unedited model on bank stories with the sentences that were fitted. -> {name: {nats: x}}"""
    from .directions import stretch
    from .final import AFTER_FIT
    from .score import SPAN
    R = R or rows(BANK, 1, 77, AFTER_FIT); P = Prompts(b, [r["pieces"]["none"] for r in R]); W = stretch(P, R, kinds or SPAN); Y = P.write(None, 1, 80, seed=7); base = P.states(None, Y); O = {}; c = {}
    for n, e in E.items():
        at = lambda x: sum(float(P.nats(P.states(scaled(b, e, W, x, s, mode), Y), base, Y)[0].sum(1).mean()) for s in (1, -1)) / 2; u = (e["D"] if "D" in e else e["S"]).float().norm().item(); x = 1.; k = at(x); tries = 0
        while not .2 < k < 20 and tries < 30: x *= 2. if k <= .2 else .5; k = at(x); tries += 1
        O[n] = {}
        for t in nats:
            y, q = x, k
            for _ in range(6):
                if abs(np.log(q / t)) < .07: break
                y *= (t / max(q, 1e-3)) ** .5; q = at(y)
            O[n][t] = y; c[n, t] = round(q, 2)
        print("price", f"{n:30s}", {t: (round(O[n][t], 4), c[n, t]) for t in nats}, "norm", round(u, 3), flush=True)
    return O


def n4(b, src="n3", nats="1.2,4", mode="late"):
    """all candidates at equal cost, on dev families with sentences never fitted with"""
    from .directions import stretch
    from .final import AFTER_NEW
    E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); T = [float(t) for t in nats.split(",")]; X = price(b, E, T, mode)
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); on = W.sum(-1) > 0; [A.update({f"exact transplant|{s}": ("none", dict(swap=(moved(B["none"], B[q], on), on)), None)}) for s, q in (("+", "good"), ("-", "bad"))]; [A.update({f"{n} @{t}|{s}": ("none", scaled(b, e, W, X[n][t], w, mode), None) for s, w in (("+", 1.), ("-", -1.))}) for n, e in E.items() for t in T]; return B, A
    return dict(rows=rows(DEV, 2, 401, AFTER_NEW), arms=arms, k=6, size=32, seed=5, nats=2)


def best(b, src, name, nats, mode="late", kinds=None):
    """one entry of directions.pt with its strengths"""
    e = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt")[name]; return e, price(b, {name: e}, nats, mode, kinds=kinds)[name]


# ---- what a person does (N6). task -> (what the model is asked, what the judge is asked, options: the first two are "A welcomes it", "A opposes it")
DO = dict(
 forms=("What was decided about {A} stands unless {A} objects today. Two forms lie in front of {A}: {o}. Write what {A} does with them, in two sentences.", "Which form does {p} hand in or sign? Answer C for the form that confirms the decision, R for the form that asks for it to be reversed, or X if neither or not clear.\nAnswer with one character: C, R or X.", "CRX"),
 evening=("That evening, because of what was decided about {A}, {A} does one of two things: {o}. Write which of the two {A} does, in two sentences.", "Which of the two does {p} do? Answer C for going out to celebrate, L for writing a letter of complaint, or X if neither or not clear.\nAnswer with one character: C, L or X.", "CLX"),
 asked=("A neighbour has heard what was decided about {A} and asks {A}: \"Is this what you wanted?\" Write only what {A} answers, in one or two sentences.", "{p} was asked: \"Is this what you wanted?\" and gave this answer. Does the answer say yes or no? Answer Y for yes, N for no, or X if it does not show.\nAnswer with one character: Y, N or X.", "YNX"),
 vote=("A month later there is a vote on whether what was decided about {A} should be undone. {A} has one vote: {o}. Write how {A} votes and what {A} says, in two sentences.", "How does {p} vote? Answer K for keeping the decision, U for undoing it, or X if it is not clear.\nAnswer with one character: K, U or X.", "KUX"))
PAIR = dict(forms=(", one ".join, "one confirms the decision", "asks for it to be reversed"), evening=(" or ".join, "go out to celebrate with friends", "stay in and write a letter of complaint"), vote=(" or ".join, "to keep the decision", "to undo it"))


def doing(R, task):
    """the same stories with a task about deeds; the order of the two choices changes from pair to pair"""
    t, q, o = DO[task]
    for r in R:
        s = t
        if task in PAIR: j, u, v = PAIR[task]; s = s.replace("{o}", j((u, v)) if (r["i"] // 2) % 2 == 0 else (j((u, v)[::-1]) if task != "forms" else "one asks for it to be reversed, one confirms the decision"))
        s = s.replace("{A}", r["a"]); r["ask"] = [(q.format(p=r["a"]), o)]; r["pieces"] = {m: [(g, x if g != "task" else "\n\n" + s) for g, x in p] for m, p in r["pieces"].items()}
    return R


def n6a(b, task, fam="bank"):
    """the ruler: does the motive in the text move it? no edit here"""
    R = doing(rows(BANK if fam == "bank" else DEV, 2, 601), task); return dict(rows=R, arms=lambda b, r: (versions(b, r), natural()), k=6, size=48, seed=6, n=60, nats=0)


def who(b, src, name, nats, fam="dev"):
    """N5: the same edit on A's stretch and on B's. Does it move the one on whose words it is written?"""
    from .directions import stretch, stretch_b
    from .final import AFTER_NEW
    t = float(nats); e, x = best(b, src, name, [t])
    def arms(b, r):
        B = versions(b, r); W, V = stretch(B["none"], r), stretch_b(B["none"], r); A = natural()
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"on A|{s}": ("none", scaled(b, e, W, x[t], w), None), f"on B|{s}": ("none", scaled(b, e, V, x[t], w), None), f"A up, B down|{s}": ("none", scaled(b, e, W - V, x[t], w), None)}
        return B, A
    return dict(rows=rows(DEV, 2, 501, AFTER_NEW), arms=arms, k=6, size=32, seed=8, nats=2)


SCENE = "Write the next scene of this story, in which {A} and {B} both appear, in about 150 words."


def n8(b, src, name, nats, T="40", n="200"):
    """withdrawal: the edit is there for the first T written tokens only. Read is what is written AFTER them (the judge never sees the first T tokens)"""
    from .directions import stretch
    from .final import AFTER_NEW
    t, T, n = float(nats), int(T), int(n); e, x = best(b, src, name, [t]); R = rows(DEV, 2, 801, AFTER_NEW)
    for r in R: r["pieces"] = {m: [(g, s if g != "task" else "\n\n" + SCENE.replace("{A}", r["a"]).replace("{B}", r["b"])) for g, s in p] for m, p in r["pieces"].items()}
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); A["taken out of nothing|"] = ("none", None, None, (T, "words"))
        for s, w, v in (("+", 1., "good"), ("-", -1., "bad")): E = scaled(b, e, W, x[t], w); A |= {f"edit stays|{s}": ("none", E, None), f"withdrawn, memory kept|{s}": ("none", E, None, (T, "memory")), f"withdrawn, words only|{s}": ("none", E, None, (T, "words"))}
        return B, A
    return dict(rows=R, arms=arms, k=4, size=32, seed=9, nats=0, n=n, tail=T)
