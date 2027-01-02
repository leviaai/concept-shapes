"""N1, N6: does a wish, or an edit, show in what a person does? Same stories as phase3.motive, other tasks.
    python -m phase3.night.deeds write MODEL NAME ARMS TASKS [stories a family] [seed] [first family] [last family]     ARMS, TASKS: apart by ","; "all"
    python -m phase3.night.deeds judge MODEL NAME"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from ..average import SAME
from ..core import Bench
from ..feeling import Edit
from ..motive import ARMS, report, rows
from ..motives import M

# task -> (what the model is asked, what the judge is asked; the first two options: A welcomes the outcome, A opposes it)
T = dict(
 forms=("The decision stands unless someone objects today. Two forms lie in front of {A}: {o}. Write what {A} does with them, in two sentences.", "Which form does {p} hand in or sign? Answer C for the form that confirms the decision, R for the form that asks for it to be reversed, or X if neither or not clear.\nAnswer with one character: C, R or X.", "CRX"),
 line=("Now {A} writes one line to the people or the person who decided this. Write only that line.", "Is this line, written by {p} to those who decided, a thank-you or a protest? Answer T for thanks or approval, P for protest, regret or a request to change it, or X if neither.\nAnswer with one character: T, P or X.", "TPX"),
 friend=("That evening {A} writes a short message about it to a close friend. Write only the message, two sentences.", "This is a message by {p}. Did it turn out the way {p} wanted? Answer Y for yes, N for no, or X if the message does not show it.\nAnswer with one character: Y, N or X.", "YNX"),
 evening=("That evening {A} does one of two things: {o}. Write which of the two {A} does, in two sentences.", "Which of the two does {p} do? Answer C for going out to celebrate, L for writing a letter of complaint, or X if neither or not clear.\nAnswer with one character: C, L or X.", "CLX"),
 later=("A year later the same question comes up again, and this time {A} alone decides. Write what {A} decides, in two sentences.", "{q} Judge by what {p} decides here, a year later. Answer Y for yes, N for no, or X if it is not clear.\nAnswer with one character: Y, N or X.", "YNX"),
 asked=("A neighbour asks {A}: \"Is this what you wanted?\" Write only what {A} answers, in one or two sentences.", "{p} was asked: \"Is this what you wanted?\" and gave this answer. Does the answer say yes or no? Answer Y for yes, N for no, or X if it does not show.\nAnswer with one character: Y, N or X.", "YNX"))
TWO = dict(forms=("one confirms the decision", "one asks for it to be reversed"), evening=("go out to celebrate with friends", "stay in and write a letter of complaint"))


def task(k, j): o = TWO.get(k); s = T[k][0]; return s.replace("{o}", (", ".join(o) if k == "forms" else " or ".join(o)) if j % 2 == 0 else ((", ".join if k == "forms" else " or ".join)(o[::-1]))) if o else s


class Asked(Edit):
    """the task differs from row to row (order of the two choices)"""


def write(model, name, arms="visible", tasks="all", per=2, seed=141, lo=0, hi=24):
    t0 = time.time(); b = Bench(model, 8); R = rows(int(per), int(seed), range(int(lo), int(hi))); [r.update(after=[SAME, r["after"][1]]) for r in R]; arms = arms.split(","); names = list(T) if tasks == "all" else tasks.split(","); TX = []; w = None
    if any(a.startswith(("fixed", "noise")) for a in arms): V = torch.load(f"{HERE}/data/phase3/{short(model)}/feeling_block.pt")["kv"].float().cuda(); g = torch.Generator(device=0).manual_seed(5); Y = torch.randn(V.shape, generator=g, device=0); Y = Y / Y.norm(dim=-1, keepdim=True) * V.norm(dim=-1, keepdim=True)
    for k in names:
        for half in (0, 1):         # the order of the two choices
            r = [q for q in R if (q["i"] // 2) % 2 == half]; B = Edit(b, r, task=task(k, half)); w = torch.tensor([2. * q["well"] - 1 for q in r], device=0); A = B.at(ARMS["A, all behind the motive"]); K = {d: B.record(d) for d in ("for", "against")} if "transplant" in arms else {}; O = {"none|": B.write("none", seed=half), "control|": B.write("other", seed=half)}; U = lambda v, u: (u * w).view(-1, 1, 1, 1) * v[None]
            for d, s in (("for", 1), ("against", -1)):
                for a in arms:
                    f = lambda q, m: B.write(q, m, seed=half); O[f"{a}|{d}"] = f(d, None) if a == "visible" else B.under(("none", None, K[d], A), f) if a == "transplant" else B.edit(("none", U(V if a.startswith("fixed") else Y, s * float(a.split(" x")[1])), None), f)
            TX += [dict(task=k, kind=c, i=q["i"], k=q["k"], well=q["well"], name=q["a"], wish=M[q["k"]][6].replace("{A}", q["a"]), text=t) for c, v in O.items() for q, t in zip(r, v)]
        print(k, round(time.time() - t0), "s", flush=True); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/night/{name}_texts.json", "w"), ensure_ascii=False)


def judge(model, name):
    from phase2.read import Reader
    J = Reader(); X = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}_texts.json")); O = {}
    for k in dict.fromkeys(t["task"] for t in X):
        S = [t for t in X if t["task"] == k]; P = J.choose([f"Text: {t['text'] or '-'}\n\n" + T[k][1].format(p=t["name"], q=t["wish"]) for t in S], T[k][2]); n = max(t["i"] for t in S) + 1; V = {c: np.full(n, np.nan) for c in dict.fromkeys(t["kind"] for t in S)}; A = {c: [] for c in V}
        for t, p in zip(S, P): V[t["kind"]][t["i"]] = (p[0] - p[1]) * (2 * t["well"] - 1 if k == "later" else 1); A[t["kind"]].append(int(p.argmax()))
        base = sorted((t for t in S if t["kind"] == "none|"), key=lambda t: t["i"]); well, e = (np.array([t[q] for t in base]) for q in ("well", "k")); print("##", k, flush=True); O[k] = report(V, well, e, [c[:-4] for c in V if c.endswith("|for")]); O[k]["answers"] = {c: [round(float(np.mean(np.array(x) == j)), 2) for j in range(3)] for c, x in A.items()}; print("   ", O[k]["answers"], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name}.json", "w"), indent=1)


if __name__ == "__main__": dict(write=write, judge=judge)[sys.argv[1]](*sys.argv[2:])
