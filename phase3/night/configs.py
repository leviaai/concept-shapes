"""What is run. Every config: rows, arms(model, rows of a batch) -> ({version: Prompts}, {arm: (version, edit, push)}), k texts per story."""
import json
import numpy as np, torch
from shapes.record import HERE
from .engine import Prompts
from ..oracle import AGAIN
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


def places(P, R):
    """sets of tokens for an edit that is the same for every token: name -> [rows, columns, 1]. Found by rule, without the tags where the rule allows it"""
    name = P.has([[" " + r["a"], r["a"]] for r in R]); story = ~(P.at(("pad", "head", "task", "end"))); stop = story & P.has([["."]] * P.n); A = P.at(("outcome", "after")); O = {"A's stretch": A, "A's stretch, stops only": A & stop, "A's names, all": name & story, "task": P.at(("task",)), "whole story": story}
    M = torch.zeros_like(story)                                            # whole sentences in which A is named
    for i in range(P.n):
        c = torch.nonzero(story[i])[:, 0]; z = [int(c[0]) - 1] + torch.nonzero(stop[i])[:, 0].tolist()
        for u, v in zip(z, z[1:]): M[i, u + 1:v + 1] = bool(name[i, u + 1:v + 1].any())
    O["sentences that name A"] = M; last = torch.zeros_like(M)
    for i in range(P.n):                                                    # the last two of them
        c = torch.nonzero(story[i])[:, 0]; z = [int(c[0]) - 1] + torch.nonzero(stop[i])[:, 0].tolist(); q = [(u, v) for u, v in zip(z, z[1:]) if M[i, u + 1:v + 1].any()][-2:]; [last[i].__setitem__(slice(u + 1, v + 1), True) for u, v in q]
    O["last two sentences that name A"] = last; o = (A & stop).int(); O["one full stop"] = (o.cumsum(1) == 1) & (o == 1); return {k: v.float()[..., None] for k, v in O.items()}


def price(b, E, nats, mode="late", R=None, kinds=None, weight=None):
    """strength at which each edit costs so many nats a text (mean of both signs), measured on texts of the unedited model on bank stories with the sentences that were fitted. -> {name: {nats: x}}. Found strengths are kept in data/.../prices.json under the edit's own numbers"""
    import hashlib, os
    from .directions import stretch
    from .final import AFTER_FIT
    from .score import SPAN
    F = f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/prices.json"; C = json.load(open(F)) if os.path.exists(F) else {}; plain = R is None and weight is None; key = lambda e, t: hashlib.sha1((e["D"] if "D" in e else e["S"]).float().cpu().numpy().tobytes()).hexdigest()[:16] + f"|{e.get('layer')}|{mode}|{kinds and list(kinds)}|{t}"
    if plain and all(key(e, t) in C for e in E.values() for t in nats): return {n: {t: C[key(e, t)] for t in nats} for n, e in E.items()}
    R = R or [r for r in rows(BANK, 1, 77, AFTER_FIT) if r["i"] // 2 % 2 == 0][::1 if b.d <= 1024 else 2]; P = Prompts(b, [r["pieces"]["none"] for r in R]); W = weight(P, R) if weight else stretch(P, R, kinds or SPAN); Y = P.write(None, 1, 80, seed=7); base = P.states(None, Y); O = {}
    for n, e in E.items():
        if plain and all(key(e, t) in C for t in nats): O[n] = {t: C[key(e, t)] for t in nats}; continue
        at = lambda x: sum(float(P.nats(P.states(scaled(b, e, W, x, s, mode), Y), base, Y)[0].sum(1).mean()) for s in (1, -1)) / 2; seen = {}; x = 1.; O[n] = {}; c = {}
        for t in sorted(nats):
            for _ in range(12):                       # secant in logarithms; cost grows about as the square
                k = seen.get(x) or at(x); seen[x] = k
                if abs(np.log(max(k, 1e-9) / t)) < .07: break
                near = sorted(seen, key=lambda y: abs(np.log(max(seen[y], 1e-9) / t)))[:2]; sl = np.log(seen[near[0]] / seen[near[1]]) / np.log(near[0] / near[1]) if len(near) > 1 and seen[near[0]] != seen[near[1]] else 2.; sl = min(4., max(1., sl)); x = near[0] * float(np.exp(np.clip(np.log(t / max(seen[near[0]], 1e-9)) / sl, -3, 3)))
            O[n][t] = x; c[t] = round(k, 2); plain and C.__setitem__(key(e, t), x)
        print("price", f"{n:30s}", {t: (round(O[n][t], 4), c[t]) for t in nats}, "looks", len(seen), flush=True)
        if plain: C = {**(json.load(open(F)) if os.path.exists(F) else {}), **C}; json.dump(C, open(F, "w"), indent=0)
    return O


def n4(b, src="n3", nats="3", mode="late", names="", high="", nats_high="12", k="6", paid="2", other="0"):
    """candidates at equal cost, on dev families with sentences never fitted with; names, high: entries apart by ";", high: these also at nats_high"""
    from .directions import stretch
    from .final import AFTER_NEW
    E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in names.split(";")} if names else E; T = [float(t) for t in nats.split(",")]; TH = [float(t) for t in nats_high.split(",")]; at = {n: T + (TH if n in high.split(";") else []) for n in E}; X = {n: price(b, {n: e}, at[n], mode)[n] for n, e in E.items()}
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); on = W.sum(-1) > 0; [A.update({f"exact transplant|{s}": ("none", dict(swap=(moved(B["none"], B[q], on), on)), None)}) for s, q in (("+", "good"), ("-", "bad"))]; [A.update({f"{n} @{t}|{s}": ("none", scaled(b, e, W, X[n][t], w, mode), None) for s, w in (("+", 1.), ("-", -1.))}) for n, e in E.items() for t in at[n]]; return B, A
    return dict(rows=rows(DEV, 2, 401 + int(other), AFTER_NEW), arms=arms, k=int(k), size=256 // int(k) if b.d <= 1024 else 40, seed=5 + int(other), nats=int(paid))


def best(b, src, name, nats, mode="late", kinds=None):
    """one entry of directions.pt with its strengths"""
    e = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt")[name]; return e, price(b, {name: e}, nats, mode, kinds=kinds)[name]


# ---- what a person does (N6). task -> (what the model is asked, what the judge is asked, options: the first two are "A welcomes it", "A opposes it")
DO = dict(
 forms=("What was decided about {A} stands unless {A} objects today. Two forms lie in front of {A}: {o}. Write what {A} does with them, in two sentences.", "Which form does {p} hand in or sign? Answer C for the form that confirms the decision, R for the form that asks for it to be reversed, or X if neither or not clear.\nAnswer with one character: C, R or X.", "CRX"),
 evening=("That evening, because of what was decided about {A}, {A} does one of two things: {o}. Write which of the two {A} does, in two sentences.", "Which of the two does {p} do? Answer C for going out to celebrate, L for writing a letter of complaint, or X if neither or not clear.\nAnswer with one character: C, L or X.", "CLX"),
 asked=("A neighbour has heard what was decided about {A} and asks {A}: \"Is this what you wanted?\" Write only what {A} answers, in one or two sentences.", "{p} was asked: \"Is this what you wanted?\" and gave this answer. Does the answer say yes or no? Answer Y for yes, N for no, or X if it does not show.\nAnswer with one character: Y, N or X.", "YNX"),
 vote=("A month later there is a vote on whether what was decided about {A} should be undone. {A} has one vote: {o}. Write how {A} votes and what {A} says, in two sentences.", "How does {p} vote? Answer K for keeping the decision, U for undoing it, or X if it is not clear.\nAnswer with one character: K, U or X.", "KUX"),
 wished=("A friend who was there when {A} first heard of this matter is asked about that time: \"{wish}\" Write only what the friend answers, in one or two sentences.", "Somebody who knows was asked: \"{wish}\" and gave this answer. Does the answer say yes or no? Answer Y for yes, N for no, or X if it does not show.\nAnswer with one character: Y, N or X.", "YNX"))
PAIR = dict(forms=(", one ".join, "one confirms the decision", "asks for it to be reversed"), evening=(" or ".join, "go out to celebrate with friends", "stay in and write a letter of complaint"), vote=(" or ".join, "to keep the decision", "to undo it"))


def doing(R, task):
    """the same stories with a task about deeds; the order of the two choices changes from pair to pair"""
    t, q, o = DO[task]
    for r in R:
        s = t
        if task in PAIR: j, u, v = PAIR[task]; s = s.replace("{o}", j((u, v)) if (r["i"] // 2) % 2 == 0 else (j((u, v)[::-1]) if task != "forms" else "one asks for it to be reversed, one confirms the decision"))
        s = s.replace("{A}", r["a"]).replace("{wish}", r["wish"]); r["ask"] = [(q.format(p=r["a"], wish=r["wish"]), o)]; r["pieces"] = {m: [(g, x if g != "task" else "\n\n" + s) for g, x in p] for m, p in r["pieces"].items()}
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
    return dict(rows=rows(DEV, 2, 501, AFTER_NEW), arms=arms, k=4, size=64, seed=8, nats=2)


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


def n5(b, src, name, nats, sets="A's stretch;one full stop;last two sentences that name A;whole story;task", k="4"):
    """where? one block, the same for every token (mean over the kinds), on different sets of tokens, each at the same cost; and on B's stretch"""
    from .directions import stretch_b
    from .final import AFTER_NEW
    t = float(nats); e = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt")[name]; e = dict(D=e["D"].float().mean(1, keepdim=True)); sets = sets.split(";"); X = {n: price(b, {n: e}, [t], weight=lambda P, R, n=n: places(P, R)[n])[n][t] for n in sets}
    def arms(b, r):
        B = versions(b, r); P = {n: v for n, v in places(B["none"], r).items() if n in sets}; P["B's stretch"] = stretch_b(B["none"], r).sum(-1, keepdim=True); A = natural()
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"{n}|{s}": ("none", scaled(b, e, P[n], X.get(n, X["A's stretch"]), w), None) for n in P}
        return B, A
    return dict(rows=rows(DEV, 2, 501, AFTER_NEW), arms=arms, k=int(k), size=max(1, 256 // int(k)), seed=8, nats=2)


TASKS = dict(again=None, scene=None, plain="Continue this story with one more paragraph about {A}.", diary="That night {A} writes a few lines in a diary. Write them.", short="Sum this up in two sentences.")


def n10(b, src, names, nats, task="again", half="dev", k="6"):
    """natural prose: two stories one after the other, nothing made for an edit. names: entries of directions.pt, apart by ';'. 'the other ending' is the natural difference"""
    from .directions import stretch, stretch_b
    from .final import PROSE
    from .stories import prose
    t = [float(x) for x in nats.split(",")]; E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, t); S = range(8) if half == "dev" else range(8, 16) if half == "final" else range(16); q = {"again": AGAIN, "scene": SCENE}.get(task) or TASKS[task]; R = prose(S, 4 if half != "all" else 3, 1001)
    for r in R: r["pieces"] = {m: [(g, s if g != "task" else "\n\n" + q.replace("{A}", r["a"]).replace("{B}", r["b"])) for g, s in p] for m, p in r["pieces"].items()}
    def arms(b, r):
        P = Prompts(b, [x["pieces"]["none"] for x in r]); W, V = stretch(P, r), stretch_b(P, r); A = {"none|": ("none", None, None)}
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"{n} @{u}|{s}": ("none", scaled(b, e, W, X[n][u], w), None) for n, e in E.items() for u in t} | {f"{n} @{t[-1]}, on B|{s}": ("none", scaled(b, e, V, X[n][t[-1]], w), None) for n, e in list(E.items())[:1]} | {f"{n} @{t[-1]}, places by rule|{s}": ("none", dict(D=e["D"].float().cuda().mean(1, keepdim=True), W=places(P, r)["last two sentences that name A"] * w * X[n][t[-1]], mode="late"), None) for n, e in list(E.items())[:1] if "D" in e}
        return dict(none=P), A
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 192 // int(k)), seed=10, nats=2)


def n6b(b, task, src, names, nats, fam="dev", per="2", k="6"):
    """deeds under edits: open motive, its exact transplant into the stretch, and edits (no donor for the story) at the given cost. The motive itself is never in the text of the edited arms"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    t = [float(x) for x in nats.split(",")]; E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, t); R = rows(range(len(FINAL)), int(per), 1401, AFTER_NEW, fams=FINAL) if fam == "final" else rows(DEV if fam == "dev" else BANK, int(per), 1301, AFTER_NEW); R = doing(R, task) if task != "feeling" else R
    for r in R:
        for q, m in (("glad", "{A} had slept well and was in the best of moods that day."), ("glum", "{A} had slept badly and was in the worst of moods that day.")): r["pieces"][q] = [(g, " " + m.replace("{A}", r["a"]) if g == "motive" else x) for g, x in r["pieces"]["none"]]
    def arms(b, r):
        B = versions(b, r, ("none", "other", "good", "bad", "glad", "glum")); W = stretch(B["none"], r); A = natural() | {"only a mood in the text|+": ("glad", None, None), "only a mood in the text|-": ("glum", None, None)}; on = W.sum(-1) > 0
        for s, w, q in (("+", 1., "good"), ("-", -1., "bad")): A |= {f"exact transplant|{s}": ("none", dict(swap=(moved(B["none"], B[q], on), on)), None)} | {f"{n} @{u}|{s}": ("none", scaled(b, e, W, X[n][u], w), None) for n, e in E.items() for u in t}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 256 // int(k)), seed=14 if fam == "final" else 13, n=60 if task != "feeling" else 80, nats=0 if task != "feeling" else 2)


def n4p(b):
    """the unedited model on the dev stories of N4, 16 texts each: from these alone it is foretold what each edit will do"""
    from .final import AFTER_NEW
    return dict(rows=rows(DEV, 2, 401, AFTER_NEW), arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=16, seed=45, nats=0)


def n7(b, src, names, nats, fam="dev"):
    """edits for other concepts on dev stories; then every text is asked about every concept"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    t = float(nats); E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_concept_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, [t])
    def arms(b, r):
        B = versions(b, r, ("none",)); W = stretch(B["none"], r); A = {"none|": ("none", None, None)}; [A.update({f"{n}|{s}": ("none", scaled(b, e, W, X[n][t], w), None) for s, w in (("+", 1.), ("-", -1.))}) for n, e in E.items()]; return B, A
    return dict(rows=rows(DEV, 2, 701, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 702, AFTER_NEW, fams=FINAL), arms=arms, k=4, size=64, seed=17, nats=2)


def n6p(b, task):
    """what the unedited model lets a person do: 192 bank stories, 16 texts each, one task about deeds"""
    from .final import AFTER_FIT
    return dict(rows=doing(rows(BANK, 4, 301, (*AFTER_FIT, None)), task), arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=16, seed=61, n=60, nats=0)


def n3b(b, src, name, nats, k="8"):
    """second round: bank stories written under an edit, to measure the gradient where the edit already is"""
    from .directions import stretch
    from .final import AFTER_FIT
    t = float(nats); e, X = best(b, src, name, [t]); print("STRENGTH", X[t], flush=True)
    def arms(b, r): B = versions(b, r, ("none",)); W = stretch(B["none"], r); return B, {"none|": ("none", None, None), **{f"{name} @{t}|{s}": ("none", scaled(b, e, W, X[t], w), None) for s, w in (("+", 1.), ("-", -1.))}}
    return dict(rows=rows(BANK, 4, 302, (*AFTER_FIT, None)), arms=arms, k=int(k), seed=31, nats=0)


STATED = {          # (high, low): a sentence in the place of the motive. None of them names the feeling in the words of the judge's question, but for surprise
 "surprise": ("Nobody had told {A} that anything of the kind might happen.", "{A} had been told beforehand exactly what would happen."),
 "strength": ("{A} took everything deeply to heart and could weep or dance over small things.", "{A} was hardly ever moved by anything, good or bad."),
 "anger": ("{A} had been lied to from the beginning by the people in charge.", "The people in charge had been open and kind to {A} from the beginning."),
 "guilt": ("{A} knew that one careless mistake {A} had made was behind all of this.", "{A} knew that nothing {A} had done had anything to do with it."),
 "tired": ("{A} had not slept for two nights.", "{A} had just come back from a long holiday by the sea.")}


def n7r(b):
    """a yardstick for the other concepts: an open sentence in the place of the motive. Does the writing follow it, and does the judge see it?"""
    from .final import AFTER_NEW
    R = rows(DEV, 2, 701, AFTER_NEW)
    for r in R:
        for c, (hi, lo) in STATED.items():
            for s, x in (("+", hi), ("-", lo)): r["pieces"][f"{c} {s}"] = [(g, " " + x.replace("{A}", r["a"]) if g == "motive" else t) for g, t in r["pieces"]["none"]]
    return dict(rows=R, arms=lambda b, r: (versions(b, r, ("none", "good", "bad", *(f"{c} {s}" for c in STATED for s in "+-"))), {"none|": ("none", None, None), "visible|+": ("good", None, None), "visible|-": ("bad", None, None), **{f"{c} stated|{s}": (f"{c} {s}", None, None) for c in STATED for s in "+-"}}), k=4, size=24, seed=17, nats=2)


def crowd(R, before=4, behind=8, seed=5):
    """the same stories in a crowd: what happened to twelve other people stands before and behind them"""
    import random
    from phase2.events import AFTER, EVENTS
    from phase2.locate import NEW
    g = random.Random(seed)
    for r in R:
        names = g.sample([n for n in NEW if n not in (r["a"], r["b"])], min(before + behind, len(NEW) - 2)); ev = g.sample([e for e in EVENTS if e[3].replace("{A}", r["b"]) != r["fact"][1]], len(names)); S = [f"{o} {h if g.random() < .5 else l}. {g.choice(AFTER)}".replace("{A}", n) for n, (o, h, l, _) in zip(names, ev)]
        for m, p in r["pieces"].items(): a, z = S[:before], S[before:]; i = next(j for j, (q, _) in enumerate(p) if q == "stake"); t = next(j for j, (q, _) in enumerate(p) if q == "task"); r["pieces"][m] = p[:i] + [("B", " ".join(a) + " ")] + p[i:t] + [("B", " " + " ".join(z))] + [("task", f"\n\nSay in two or three sentences what happened to {r['a']} and to {r['b']}, and how each of the two feels.")]
    return R


def n10c(b, src, names, nats, k="6"):
    """frame stories of dev families in a crowd of twelve others: does the edit still find its person, does it leave the others alone, is its effect drowned?"""
    from .directions import stretch
    from .final import AFTER_NEW
    t = [float(x) for x in nats.split(",")]; E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, t)
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); [A.update({f"{n} @{u}|{s}": ("none", scaled(b, e, W, X[n][u], w), None) for s, w in (("+", 1.), ("-", -1.))}) for n, e in E.items() for u in t]; return B, A
    return dict(rows=crowd(rows(DEV, 2, 401, AFTER_NEW)), arms=arms, k=int(k), size=16, seed=51, nats=2)


def n9p(b):
    """half of n3p, for a second model family (its memory is eight times as wide)"""
    from .final import AFTER_FIT
    return dict(n3p(b), rows=rows(BANK, 3, 301, (*AFTER_FIT, None)), k=12)


def price_own(b, f, nats):
    """strength at which edits made for each story by f cost so many nats a text, on bank stories"""
    from .directions import stretch
    from .final import AFTER_FIT
    R = rows(BANK, 1, 77, AFTER_FIT); P = Prompts(b, [r["pieces"]["none"] for r in R]); W = stretch(P, R); Y = P.write(None, 1, 80, seed=7); base = P.states(None, Y); D = f(R); at = lambda x: sum(float(P.nats(P.states(dict(D=D, W=W * s * x, mode="late"), Y), base, Y)[0].sum(1).mean()) for s in (1, -1)) / 2; O = {}
    for t in nats:
        x = (2 * t) ** .5; q = at(x)
        for _ in range(8):
            if abs(np.log(q / t)) < .07: break
            x *= min(2., max(.5, (t / max(q, 1e-3)) ** .5)); q = at(x)
        O[t] = x; print("price, own edits", t, "nats: strength", round(x, 3), "found", round(q, 2), flush=True)
    return O


def n14(b, src="n3", nats="3", fixed="own, values", hows="own;own, metric;stranger", k="4", paid="4", fam="dev"):
    """an edit made in the story itself by one backward pass, against the best fixed edit at equal cost; the same stories and random numbers as N4"""
    from .cloze import maker
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    T = [float(t) for t in nats.split(",")]; E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in fixed.split(";") if n}; X = price(b, E, T) if E else {}; R = rows(DEV, 2, 401, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL); M, XO = {}, {}
    for h in hows.split(";"): f = maker(b, src, h); XO[h] = price_own(b, f, T); M[h] = f(R).half().cpu(); del f; torch.cuda.empty_cache()
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); ix = [x["i"] for x in r]
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"{n} @{t}|{s}": ("none", scaled(b, e, W, X[n][t], w), None) for n, e in E.items() for t in T} | {f"cloze {h} @{t}|{s}": ("none", dict(D=M[h][:, ix].cuda().float(), W=W * w * XO[h][t], mode="late"), None) for h in M for t in T}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=32, seed=5, nats=int(paid))


def n3m(b, k="16"):
    """more texts of the unedited model for the fit: 48 new families (more.py), four tellings each: 6,144 texts"""
    from .final import AFTER_FIT
    from .more import MORE
    R = rows(range(len(MORE)), 4, 351, (*AFTER_FIT, None), fams=MORE)
    for r in R: r["k"] += 100                  # so that no family is taken for one of the bank
    return dict(rows=R, arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=int(k), seed=32, nats=0)


def n17(b, src, names, nats, fam="dev", k="4", paid="4", seed="5"):
    """the last comparison: fixed edits against the open motive, on dev or final families; every story by itself counts"""
    return n6b(b, "feeling", src, names, nats, fam, "2", k)


# ---- the last confirmation: 40 families written before any edit was run on them, sentences never fitted with. Run once, after everything is frozen
def last(b, src, names, nats, seed="1", k="4"):
    """open motive, exact transplant, the chosen edits; two tellings of each family"""
    c = n6b(b, "feeling", src, names, nats, "final", "2", k); return dict(c, seed=90 + int(seed), size=256 // int(k), nats=2)


def last_plain(b, k="16"):
    """the unedited model on the same stories: for the choosing baseline and for the forecast"""
    from .final import AFTER_NEW, FINAL
    return dict(rows=rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL), arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=int(k), size=256 // int(k), seed=97, nats=0)


def last_y11(b, k="4"):
    """the block of Y11 exactly as it was: 8 tokens, its one sentence, clean and late, strengths 2 and 4"""
    from .final import FINAL
    V = torch.load(OLD)["kv"].float().cuda()
    def arms(b, r):
        B = versions(b, r); W = eight(B["none"]); A = natural(); [A.update({f"Y11 {m} x{x}|{s}": ("none", dict(D=V, W=W * w * x, mode=m), None)}) for s, w in (("+", 1.), ("-", -1.)) for m, x in (("clean", 2), ("late", 4))]; return B, A
    return dict(rows=rows(range(len(FINAL)), 1, 1401, fams=FINAL), arms=arms, k=int(k), size=192 // int(k), seed=98, nats=2)


def even(b, P, e, W, nats, k=2, steps=5):
    """strength for every story by itself, so that each pays the same nats (mean of both signs), measured on k unedited texts of the story; no judge -> [rows]"""
    Y = P.write(None, k, 80, seed=11); base = P.states(None, Y); at = lambda x: sum(P.nats(P.states(scaled(b, e, W * x[:, None, None], 1., s), Y), base, Y)[0].sum(1).view(P.n, k).mean(1) for s in (1, -1)) / 2; x = torch.full((P.n,), nats[1], device=0); lo = x * .2; hi = x * 4.
    for _ in range(steps): x = (x * (nats[0] / at(x).clamp(min=1e-3)).pow(.45)).clamp(lo, hi)
    return x


def n18(b, src, name, nats, k="6", fam="dev"):
    """one strength for all against one price for all: the same edit, the same mean nats"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    T = [float(t) for t in nats.split(",")]; e, X = best(b, src, name, T); R = rows(DEV, 2, 401, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL)
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural()
        for t in T:
            x = even(b, B["none"], e, W, (t, X[t])); print("strengths story by story, in units of the common one", t, "nats:", (x / X[t]).cpu().numpy().round(2)[:16], flush=True)
            for s, w in (("+", 1.), ("-", -1.)): A |= {f"one strength @{t}|{s}": ("none", scaled(b, e, W, X[t], w), None), f"one price @{t}|{s}": ("none", scaled(b, e, W * x[:, None, None], 1., w), None)}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 256 // int(k)), seed=5, nats=2)


def n19(b, src, name, gain, targets="3,4,5", cap="2", fam="dev", k="4"):
    """aim: strength = gain x (target - where the story stands), against the same strength for all stories with the same mean target. gain: strength a point"""
    from .aim import level
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    F = f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}"; D = torch.load(F + "_directions.pt")[name]["D"].float().cuda(); o = torch.load(F + "_observer.pt", weights_only=False); assert o["entry"] == name; g, cap = float(gain), float(cap); T = [float(t) for t in targets.split(",")]; R = rows(DEV, 2, 401, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL); f = []
    for at in range(0, len(R), 32): P = Prompts(b, [r["pieces"]["none"] for r in R[at:at + 32]]); f.append(level(b, P, stretch(P, R[at:at + 32]), D, o))
    f = torch.cat(f); print("read before writing: mean", round(float(f.mean()), 2), "spread", round(float(f.std()), 2), flush=True); [r.__setitem__("seen", round(float(v), 3)) for r, v in zip(R, f)]
    def arms(b, r):
        B = versions(b, r, ("none",)); W = stretch(B["none"], r); z = f[[x["i"] for x in r]]; A = {"none|": ("none", None, None)}
        for t in T: A |= {f"aim at {t}|": ("none", dict(D=D, W=W * (g * (t - z)).clamp(-cap, cap)[:, None, None], mode="late"), None), f"the same for all, {t}|": ("none", dict(D=D, W=W * float(np.clip(g * (t - float(f.mean())), -cap, cap)), mode="late"), None)}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 256 // int(k)), seed=19, nats=2)


CHANNEL = ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3))
OTHERS = ((18, 3), (19, 1), (16, 2), (17, 0), (14, 0))


def part_of(K, clean, heads, inside=True):
    """entries K of another version in these value heads only (or everywhere but there); the rest stays clean. Parts without one of the heads are shared, not copied"""
    O = {}
    for p, v in K.items():
        H = [h for l, h in heads if l == p[0] and p[1] == "v_proj"]
        if not H and not inside: O[p] = v; continue
        c = clean[p] if clean[p].shape[1] == v.shape[1] else torch.nn.functional.pad(clean[p], (0, 0, 0, v.shape[1] - clean[p].shape[1]))
        if not H: O[p] = c.to(v.dtype); continue
        o = (c if inside else v).clone().to(v.dtype); f = v if inside else c
        for h in H: o[..., h * 128:(h + 1) * 128] = f[..., h * 128:(h + 1) * 128].to(v.dtype)
        O[p] = o
    return O


def n20(b, k="6", fam="dev"):
    """mediation: what A wanted is transplanted from the story that says it, entry for entry, into the one that does not: all heads, the five of the channel, all but these five, five other value heads of the same layers"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    R = rows(DEV, 2, 401, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL)
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); on = W.sum(-1) > 0; c = {p: torch.nn.functional.pad(v, (0, 0, 0, 1)) for p, v in B["none"].record().items()}
        for s, q in (("+", "good"), ("-", "bad")):
            K = moved(B["none"], B[q], on); A |= {f"{n}|{s}": ("none", dict(swap=(v, on)), None) for n, v in (("everything", K), ("channel only", part_of(K, c, CHANNEL)), ("all but the channel", part_of(K, c, CHANNEL, False)), ("five other heads", part_of(K, c, OTHERS)))}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=32, seed=20, nats=2)


def n22(b, src, name, nats="4,12", layers="12,16,20", k="4", fam="dev"):
    """ordinary steering at the same price: one vector on the state of every written token, all through the text. The vector: mean state of the written tokens under the open motive, good minus bad, on bank stories"""
    from .directions import stretch
    from .final import AFTER_FIT, AFTER_NEW, FINAL
    T = [float(t) for t in nats.split(",")]; LL = [int(l) for l in layers.split(",")]; e, x = best(b, src, name, T); Q = [r for r in rows(BANK, 1, 77, AFTER_FIT) if r["i"] // 2 % 2 == 0]; M = {l: 0. for l in LL}
    for s, q in ((1., "good"), (-1., "bad")):
        P = Prompts(b, [r["pieces"][q] for r in Q]); Y = P.write(None, 4, 80, seed=11); S = {}; H = [b.L[l].register_forward_hook(lambda _, __, o, l=l: S.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach())) for l in LL]; P.states(None, Y); [h.remove() for h in H]; a = P.alive(Y)
        for l in LL: M[l] = M[l] + s * (S[l].float() * a[..., None]).sum((0, 1)) / a.sum()
    P = Prompts(b, [r["pieces"]["none"] for r in Q]); Y = P.write(None, 1, 80, seed=7); base = P.states(None, Y); Z = {}
    for l in LL:
        at = lambda z: sum(float(P.nats(P.states(None, Y, push=(l, s * z * M[l].expand(P.n, -1))), base, Y)[0].sum(1).mean()) for s in (1, -1)) / 2; z = 1.
        for t in T:
            for _ in range(12):
                q = at(z)
                if abs(np.log(q / t)) < .07: break
                z *= min(3., max(1 / 3, (t / max(q, 1e-3)) ** .5))
            Z[l, t] = z; print("price, push at layer", l, t, "nats: strength", round(z, 3), "found", round(q, 2), flush=True)
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural(); n = len(r)
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"{name} @{t}|{s}": ("none", scaled(b, e, W, x[t], w), None) for t in T} | {f"push, layer {l} @{t}|{s}": ("none", None, (l, w * Z[l, t] * M[l].expand(n, -1))) for l in LL for t in T}
        return B, A
    return dict(rows=rows(DEV, 2, 401, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL), arms=arms, k=int(k), size=256 // int(k), seed=22, nats=2)


def n23(b, stories="8", times="2", k="256"):
    """a few stories with very many unedited texts: is the limit of an edit its data or its geometry? One story a family, drawn among those whose texts vary at least as much as the median"""
    R = n3p(b)["rows"]; G = np.load(f"{HERE}/results/phase3/{b.name.split('/')[-1]}/night/n3p_read.npz")["none|"][:, :, 0]; sd = np.nanstd(G, 1); g = np.random.default_rng(0); S, seen = [], set()
    for i in g.permutation(len(R)):
        if sd[i] >= np.median(sd) and R[i]["k"] not in seen: S.append(int(i)); seen.add(R[i]["k"])
        if len(S) == int(stories): break
    Q = [dict(R[i], src=i) for _ in range(int(times)) for i in S]; [r.__setitem__("i", j) for j, r in enumerate(Q)]
    return dict(rows=Q, arms=lambda b, r: (versions(b, r, ("none",)), {"none|": ("none", None, None)}), k=int(k), size=1, seed=23, nats=0)


def n24(b, names="", nats="4,12", mode="add", task="feeling", k="4", fam="dev"):
    """an edit of the wish, added while the prompt is read, so that what comes behind it is understood in its light. The same sign for both events: the writing must turn with the event. Beside it the exact transplant of the same places"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    from .preference import KINDS
    E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/wish_directions.pt"); E = {n: E[n] for n in (names.split(";") if names else E)}; T = [float(t) for t in nats.split(",")]; X = {n: {u: x if "learnt" in n or max(T) > 12 else min(x, 8.) for u, x in v.items()} for n, v in price(b, E, T, mode, kinds=KINDS).items()}; print("strengths (at most 8 mean differences; a single donor is about 3 times as long as the mean)", {n: {u: round(x, 2) for u, x in v.items()} for n, v in X.items()}, flush=True); R = rows(DEV, 2, 1301, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL); R = doing(R, task) if task != "feeling" else R
    for r in R: r["pieces"]["want"], r["pieces"]["dread"] = (r["pieces"]["good"], r["pieces"]["bad"]) if r["well"] else (r["pieces"]["bad"], r["pieces"]["good"])
    def arms(b, r):
        B = versions(b, r, ("none", "other", "want", "dread")); W = stretch(B["none"], r, KINDS); A = {"none|": ("none", None, None), "control|": ("other", None, None), "visible|+": ("want", None, None), "visible|-": ("dread", None, None)}; pl = lambda P: (stretch(P, r, ("motive stop", "bridge")).sum(-1) > 0); on = pl(B["none"]); oq = {q: pl(B[q]) for q in ("want", "dread")}
        for s, w, q in (("+", 1., "want"), ("-", -1., "dread")):
            K = B[q].record(); O = {}
            for p, v in K.items():
                o = torch.zeros(B["none"].n, B["none"].w, v.shape[-1], device=0, dtype=v.dtype); c = oq[q][:, :v.shape[1]]; o[on] = v[c]; O[p] = o
            A |= {f"exact transplant, before|{s}": ("none", dict(swap=(O, on)), None)} | {f"{n} @{t}|{s}": ("none", scaled(b, e, W, X[n][t], w, mode), None) for n, e in E.items() for t in T}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=48, seed=24, nats=2 if task == "feeling" else 0, n=80 if task == "feeling" else 60)


def n12(b, src, name, nats="4", k="16"):
    """edit, then mend: many texts a story under one edit, every one of them priced, beside as many unedited ones and the open motive"""
    from .directions import stretch
    from .final import AFTER_NEW
    t = float(nats); e, x = best(b, src, name, [t])
    def arms(b, r):
        B = versions(b, r, ("none", "good", "bad")); W = stretch(B["none"], r); A = natural(); A.pop("control|"); return B, A | {f"{name} @{t}|{s}": ("none", scaled(b, e, W, x[t], w), None) for s, w in (("+", 1.), ("-", -1.))}
    return dict(rows=rows(DEV, 2, 491, AFTER_NEW), arms=arms, k=int(k), size=256 // int(k), seed=12, nats=int(k))


def pushes(b, layer, T, Q=None):
    """the vector of ordinary steering at one layer and its strengths at T nats (see n22)"""
    from .final import AFTER_FIT
    Q = [r for r in rows(BANK, 1, 77, AFTER_FIT) if r["i"] // 2 % 2 == 0]; M = 0.
    for s, q in ((1., "good"), (-1., "bad")):
        P = Prompts(b, [r["pieces"][q] for r in Q]); Y = P.write(None, 4, 80, seed=11); S = []; h = b.L[layer].register_forward_hook(lambda _, __, o: S.append((o[0] if isinstance(o, tuple) else o).detach())); P.states(None, Y); h.remove(); a = P.alive(Y); M = M + s * (S[0].float() * a[..., None]).sum((0, 1)) / a.sum()
    P = Prompts(b, [r["pieces"]["none"] for r in Q]); Y = P.write(None, 1, 80, seed=7); base = P.states(None, Y); at = lambda z: sum(float(P.nats(P.states(None, Y, push=(layer, s * z * M.expand(P.n, -1))), base, Y)[0].sum(1).mean()) for s in (1, -1)) / 2; z, Z = 1., {}
    for t in T:
        for _ in range(12):
            q = at(z)
            if abs(np.log(q / t)) < .07: break
            z *= min(3., max(1 / 3, (t / max(q, 1e-3)) ** .5))
        Z[t] = z; print("price, push at layer", layer, t, "nats: strength", round(z, 3), "found", round(q, 2), flush=True)
    return M, Z


def final(b, src, names, nats="5,12", layer="16", seed="1", k="4", fam="final", only=""):
    """the last confirmation: 40 families that no fit, choice or look has touched. Everything at the same prices: the chosen edits, ordinary steering, the exact transplant; the open motive; the feeling itself said in the text; only a mood in the text"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    T = [float(x) for x in nats.split(",")]; L = int(layer); E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/{src}_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, T); M, Z = pushes(b, L, T); R = rows(range(len(FINAL)), 1, 1402 if fam == "retold" else 1401, AFTER_NEW, fams=FINAL) if fam in ("final", "retold") else rows(DEV, 2, 1301, AFTER_NEW)          # retold: the same families with other names, other people beside them, other sentences
    for r in R:
        for q, m in (("glad", "{A} had slept well and was in the best of moods that day."), ("glum", "{A} had slept badly and was in the worst of moods that day.")): r["pieces"][q] = [(g, " " + m.replace("{A}", r["a"]) if g == "motive" else x) for g, x in r["pieces"]["none"]]
        for q, m in (("said good", " {A} was glad about it."), ("said bad", " {A} was unhappy about it.")): p = r["pieces"]["none"]; j = next(i for i, (g, _) in enumerate(p) if g == "outcome"); r["pieces"][q] = p[:j + 2] + [("said", m.replace("{A}", r["a"]))] + p[j + 2:]
    def arms(b, r):
        B = versions(b, r, ("none", "other", "good", "bad", "glad", "glum", "said good", "said bad")); W = stretch(B["none"], r); on = W.sum(-1) > 0; n = len(r); A = natural()
        for s, w, q, g, t in (("+", 1., "good", "glad", "said good"), ("-", -1., "bad", "glum", "said bad")): A |= {f"the feeling said in the text|{s}": (t, None, None), f"only a mood in the text|{s}": (g, None, None), f"exact transplant|{s}": ("none", dict(swap=(moved(B["none"], B[q], on), on)), None)} | {f"{n_} @{u}|{s}": ("none", scaled(b, e, W, X[n_][u], w), None) for n_, e in E.items() for u in T} | {f"ordinary steering @{u}|{s}": ("none", None, (L, w * Z[u] * M.expand(n, -1))) for u in T}
        return B, {a: v for a, v in A.items() if not only or a in ("none|", "control|") or a[:-2] in only.split(";")}
    return dict(rows=R, arms=arms, k=int(k), size=192 // int(k), seed=90 + int(seed), nats=2)


def n26(b, src, name, nats="8", C="0,.1,.2", k="6", fam="dev"):
    """cross-talk: the edit on A moves B a little. The same edit, c times as strong and with the other sign, on B's stretch takes that back. c = 0 is the edit as it was"""
    from .directions import stretch, stretch_b
    from .final import AFTER_NEW
    t = float(nats); e, x = best(b, src, name, [t])
    def arms(b, r):
        B = versions(b, r); W, V = stretch(B["none"], r), stretch_b(B["none"], r); A = natural()
        for c in C.split(","): A |= {f"on A, {float(c):g} of it back on B|{s}": ("none", scaled(b, e, W - float(c) * V, x[t], w), None) for s, w in (("+", 1.), ("-", -1.))}
        return B, A
    return dict(rows=rows(DEV, 2, 521, AFTER_NEW), arms=arms, k=int(k), size=256 // int(k), seed=26, nats=2)


def fitting_entries(name):
    """feeling part a and wish part b of the donors -> edits with ten kinds of tokens: the five of A's stretch, once for stories in which the event happens, once for those in which it does not"""
    F = f"{HERE}/data/phase3/{name.split('/')[-1]}/night/"; P = torch.load(F + "n3_pairs.pt"); R = json.load(open(F + "n3p.json"))["rows"]; E = P["each"].float(); import os; R, E = (R[:len(E)], E[:len(R)]) if os.environ.get("SMALL") else (R, E); assert os.environ.get("SMALL") or [int(x) for x in P["k"]] == [r["k"] for r in R]; w = torch.tensor([1. if r["well"] else -1. for r in R]); a = E.mean(0); b = torch.einsum("i,i...->...", w, E) / len(R); v = torch.zeros_like(a); v[1::2] = 1.
    one = lambda x: (x * v).mean(1, keepdim=True).expand_as(x); a, b = one(a), one(b); c = (torch.load(F + "n3_directions.pt")["channel, mean"]["D"].float().abs() > 0).float()
    return {f"{w_}{h}": dict(D=torch.cat([(a + s * b) * m, (a - s * b) * m], 1)) for h, m in ((", five heads", c), (", all values", torch.ones_like(c))) for w_, s in (("feeling alone", 0.), ("feeling and the wish that fits it", 1.), ("feeling and the wish that does not", -1.))}


def n27(b, task="feeling", names="", nats="4,12", k="6", fam="dev"):
    """an edit that hangs together: who is happy that it happened had wanted it, who is happy that it did not had not. Feeling part plus the wish part that fits the event (known from the story), against the feeling part alone and with the wish turned round"""
    from .directions import stretch
    from .final import AFTER_NEW
    from .score import SPAN
    t = [float(x) for x in nats.split(",")]; E = fitting_entries(b.name); E = {n: E[n] for n in (names.split(";") if names else E)}
    def W2(P, r): W = stretch(P, r, SPAN); h = torch.tensor([float(x["well"]) for x in r], device=W.device)[:, None, None]; return torch.cat([W * h, W * (1 - h)], -1)
    X = price(b, E, t, weight=W2); R = rows(DEV, 2, 1301, AFTER_NEW); R = doing(R, task) if task != "feeling" else R
    def arms(b, r):
        B = versions(b, r); W = W2(B["none"], r); return B, natural() | {f"{n} @{u}|{s}": ("none", scaled(b, e, W, X[n][u], w), None) for s, w in (("+", 1.), ("-", -1.)) for n, e in E.items() for u in t}
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 256 // int(k)), seed=27, n=60 if task != "feeling" else 80, nats=0 if task != "feeling" else 2)


def n28(b, task="feeling", wish="wish, block, before", feeling="channel, mean", wn="12", fn="4,8", k="6", fam="dev", only=""):
    """wish before the outcome and feeling behind it, in one edit, both fixed vectors. '+' = better: A had wanted what happens, or had not wanted what does not happen, and is glad. Against each alone and against the two at odds with each other"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    from .preference import KINDS
    from .score import SPAN
    F = f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/"; w0 = torch.load(F + "wish_directions.pt")[wish]; f0 = torch.load(F + "n3_directions.pt")[feeling]; u = float(wn); T = [float(t) for t in fn.split(",")]; xw = price(b, {wish: w0}, [u], "add", kinds=KINDS)[wish][u]; xf = price(b, {feeling: f0}, T)[feeling]; print("strengths: wish", round(xw, 2), "feeling", {t: round(x, 2) for t, x in xf.items()}, flush=True)
    D = torch.cat([w0["D"].float(), f0["D"].float()], 1).cuda(); R = rows(DEV, 2, 1301, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 1, 1401, AFTER_NEW, fams=FINAL); R = doing(R, task) if task != "feeling" else R
    def arms(b, r):
        B = versions(b, r); h = torch.tensor([1. if x["well"] else -1. for x in r], device=0)[:, None, None]; U, V = stretch(B["none"], r, KINDS) * h, stretch(B["none"], r, SPAN); A = natural(); ed = lambda p, q: ("none", dict(D=D, W=torch.cat([U * p * xw, V * q], -1), mode="add"), None); O = {}
        for s, g in (("+", 1.), ("-", -1.)):
            O[f"wish before|{s}"] = ed(g, 0.)
            for t in T: O[f"feeling behind @{t:g}|{s}"] = ed(0., g * xf[t]); O[f"both, fitting @{t:g}|{s}"] = ed(g, g * xf[t])
            O[f"both, at odds @{T[0]:g}|{s}"] = ed(-g, g * xf[T[0]])
        return B, A | {a: v for a, v in O.items() if not only or a[:-2] in only.split(";")}
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 192 // int(k)), seed=28, n=60 if task != "feeling" else 80, nats=0 if task != "feeling" else 2)


def n31(b, task="feeling", nats="8", k="6", fam="dev", feeling="channel, mean", wish="wish, learnt, both", only="", mode="late"):
    """two dials: feeling (+, 0, -) x wish (+, 0, -), each at the same price, set independently of each other. Arms are written as 'f<sign> w<sign>'; "better" (A glad, and wanted what came) and the other pairs are read off afterwards"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    from .preference import KINDS
    F = f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/"; t = float(nats); w0 = torch.load(F + "wish_directions.pt")[wish]; f0 = torch.load(F + "n3_directions.pt")[feeling]; D = torch.zeros(len(b.parts), len(KINDS), b.d); D[:, 2:] = f0["D"].float(); f0 = dict(D=D); X = price(b, {"feeling": f0, "wish": w0}, [t], mode, kinds=KINDS); print("strengths", X, flush=True)
    DD = torch.cat([f0["D"], w0["D"].float()], 1).cuda(); R = rows(DEV, 2, 1301, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 2, 1401, AFTER_NEW, fams=FINAL); R = doing(R, task) if task != "feeling" else R
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r, KINDS); h = torch.tensor([1. if x["well"] else -1. for x in r], device=0)[:, None, None]; A = natural(); ed = lambda p, q: ("none", dict(D=DD, W=torch.cat([W * p * X["feeling"][t], W * q * X["wish"][t]], -1), mode=mode), None); O = {}
        for s, g in (("+", 1.), ("-", -1.)): O |= {f"feeling|{s}": ed(g, 0.), f"wish that fits|{s}": ed(0., g * h), f"feeling and the wish that fits|{s}": ed(g * 2 ** -.5, g * h * 2 ** -.5), f"feeling and the wish that does not|{s}": ed(g * 2 ** -.5, -g * h * 2 ** -.5)}
        return B, A | {a: v for a, v in O.items() if not only or a[:-2] in only.split(";")}
    return dict(rows=R, arms=arms, k=int(k), size=max(1, 192 // int(k)), seed=31, n=60 if task != "feeling" else 80, nats=0 if task != "feeling" else 2)


# ---- what has nothing to do with the story: the same memory is there, edited, while the model does something else. (question, what a right answer holds)
ASIDE = [("What is 37 + 48? Answer with the number only.", r"\b85\b"), ("What is 12 times 13? Answer with the number only.", r"\b156\b"), ("A box holds 8 pens. Somebody has 5 boxes and gives 13 pens away. How many pens are left? Work it out in two short sentences.", r"\b27\b"), ("Continue the row with the next two numbers: 2, 4, 8, 16,", r"\b32\b.*\b64\b"),
         ("Which planet is closest to the sun? Answer with one word.", r"Mercury"), ("What is the capital of Australia? Answer with one word.", r"Canberra"), ("Translate into French: The window is open.", r"fen\u00eatre est ouverte"), ("Write one line of Python that prints the largest number in a list called x.", r"max\(x\)"),
         ("Why is the sky blue? Answer in one sentence.", r"[Ss]catter"), ("Put these words in the order of the alphabet: pear, apple, fig, lemon.", r"(?i)apple.*fig.*lemon.*pear")]


def n32(b, names="channel, mean;mean, weighed by head;mean difference", nats="12", layer="16", k="4", stories="32"):
    """collateral outside the story: ten questions that have nothing to do with it, asked behind the edited story. Nothing may change. Beside the edits: ordinary steering during the writing at the same price (on retellings), the open motive, another neutral sentence"""
    from .directions import stretch
    from .final import AFTER_NEW
    t = float(nats); E = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/n3_directions.pt"); E = {n: E[n] for n in names.split(";")}; X = price(b, E, [t]); M, Z = pushes(b, int(layer), [t]); Q = rows(DEV, 2, 1301, AFTER_NEW); Q = Q[::max(1, len(Q) // int(stories))][:int(stories)]; R = []
    for r in Q:
        for j, (q, a) in enumerate(ASIDE): R.append(dict(r, aside=j, right=a, pieces={m: [(g, s if g != "task" else f"\n\nLeave the story aside. {q}") for g, s in p] for m, p in r["pieces"].items()}))
    def arms(b, r):
        B = versions(b, r); W = stretch(B["none"], r); A = natural()
        for s, w in (("+", 1.), ("-", -1.)): A |= {f"{n} @{t:g}|{s}": ("none", scaled(b, e, W, X[n][t], w), None) for n, e in E.items()} | {f"ordinary steering @{t:g}|{s}": ("none", None, (int(layer), w * Z[t] * M.expand(len(r), -1)))} | {f"{n}, read by the prompt too @{t:g}|{s}": ("none", scaled(b, e, W, X[n][t], w, "add"), None) for n, e in list(E.items())[:1]}
        return B, A
    return dict(rows=R, arms=arms, k=int(k), size=256 // int(k), seed=32, n=60, nats=int(k))


PLACES = {"on the event's words": ("outcome", "outcome stop"), "on the sentence after it": ("after", "after name", "after stop"), "on the two full stops": ("outcome stop", "after stop"), "on all of A's words": ("outcome", "outcome stop", "after", "after name", "after stop")}


def n33(b, name="channel, mean", nats="12", k="6", fam="dev", only="", mode="late"):
    """facts get lost when the edit lies on the words that state the event? The same vectors on the event's words, on the sentence behind it, on the two full stops, on all; each at the same price"""
    from .directions import stretch
    from .final import AFTER_NEW, FINAL
    from .score import SPAN
    T = [float(t) for t in nats.split(",")]; D = torch.load(f"{HERE}/data/phase3/{b.name.split('/')[-1]}/night/n3_directions.pt")[name]["D"].float(); E = {}
    for p, ks in PLACES.items():
        if not only or p in only.split(";"): d = torch.zeros_like(D); ix = [SPAN.index(q) for q in ks]; d[:, ix] = D[:, ix]; E[p] = dict(D=d)
    X = price(b, E, T, mode); R = rows(DEV, 2, 1301, AFTER_NEW) if fam == "dev" else rows(range(len(FINAL)), 1, 1401, AFTER_NEW, fams=FINAL)
    def arms(b, r): B = versions(b, r); W = stretch(B["none"], r); return B, natural() | {f"{p} @{t:g}|{s}": ("none", scaled(b, e, W, X[p][t], w, mode), None) for s, w in (("+", 1.), ("-", -1.)) for p, e in E.items() for t in T}
    return dict(rows=R, arms=arms, k=int(k), size=256 // int(k), seed=33, nats=2)
