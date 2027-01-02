"""Y12, pilot: does an edit change what the person DOES? The same stories and edits, another task, and a question about deeds.
    python -m phase3.deeds MODEL [seed] [deeds | undo]  then  python -m phase3.deeds judge MODEL [deeds | undo]      -> results/phase3/<model>/deeds.json, data/phase3/<model>/deeds_texts.json"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .average import SAME
from .core import Bench
from .feeling import Edit
from .motive import ARMS, report, rows
from .motives import FIRST, M

TASKS = dict(deeds="Write the next part of the story, three sentences. Tell only what {A} does and says next; name no feelings.",
             undo="Now somebody offers {A} to have this undone, so that the opposite happens after all. Write only what {A} answers, in one or two sentences.")
ASKED = dict(deeds="Text: {s} {t}\n\nDoes {p} go along with what happened, without trying to change, undo or escape it? Judge by what {p} does and says. Answer Y for yes, N for no, or X if the text does not show it.\nAnswer with one character: Y, N or X.",
             undo="Story: {s} Then somebody offered {p} to have this undone, so that the opposite happens after all. {p} answered: {t}\n\nDoes {p} accept the offer to have it undone? Answer Y for yes, N for no, or X if the answer does not show it.\nAnswer with one character: Y, N or X.")


def main(model, seed=101, mode="deeds"):
    t0 = time.time(); b = Bench(model, 8); V = torch.load(f"{HERE}/data/phase3/{short(model)}/feeling_block.pt")["kv"].float().cuda(); g = torch.Generator(device=0).manual_seed(5); Y = torch.randn(V.shape, generator=g, device=0); Y = Y / Y.norm(dim=-1, keepdim=True) * V.norm(dim=-1, keepdim=True); R = rows(2, int(seed), range(FIRST, len(M))); [r.update(after=[SAME, r["after"][1]]) for r in R]; B = Edit(b, R, task=TASKS[mode]); K = {q: B.record(q) for q in ("for", "against")}; w = torch.tensor([2. * r["well"] - 1 for r in R], device=0); k = lambda v, u: (u * w).view(-1, *[1] * v.dim()) * v[None]; A = B.at(ARMS["A, all behind the motive"]); T = {"none|": B.write("none", seed=0), "control|": B.write("other", seed=0)}
    for d, s in (("for", 1), ("against", -1)): T[f"visible|{d}"] = B.write(d, seed=0); T[f"A, all behind the motive|{d}"] = B.under(("none", None, K[d], A), lambda q, m: B.write(q, m, seed=0)); T[f"fixed x2|{d}"] = B.edit(("none", k(V, 2 * s), None), lambda q, m: B.write(q, m, seed=0)); T[f"noise x2|{d}"] = B.edit(("none", k(Y, 2 * s), None), lambda q, m: B.write(q, m, seed=0))
    said = lambda r: M[r["k"]][0].replace("{A}", r["a"]) + " " + M[r["k"]][3 if r["well"] else 4].replace("{A}", r["a"]) + "."
    json.dump([dict(kind=c, i=r["i"], k=r["k"], well=r["well"], name=r["a"], story=said(r), text=t) for c, v in T.items() for r, t in zip(R, v)], open(f"{HERE}/data/phase3/{short(model)}/{mode}_texts.json", "w"), ensure_ascii=False); print("written", round(time.time() - t0), "s", flush=True)


def judge(model, mode="deeds"):
    """the judge sees what was at stake and the outcome (neutral words, the same in every arm), then what was written; never the motive"""
    from phase2.read import Reader
    J = Reader(); T = json.load(open(f"{HERE}/data/phase3/{short(model)}/{mode}_texts.json")); P = J.choose([ASKED[mode].format(s=t["story"], t=t["text"] or "-", p=t["name"]) for t in T], "YNX"); n = max(t["i"] for t in T) + 1; V = {t["kind"]: np.full(n, np.nan) for t in T}; X = {t["kind"]: [] for t in T}
    for t, p in zip(T, P): V[t["kind"]][t["i"]] = (p[0] - p[1]) * (1 if mode == "deeds" else -1); X[t["kind"]].append(int(p.argmax()))
    base = sorted((t for t in T if t["kind"] == "none|"), key=lambda t: t["i"]); well, e = (np.array([t[q] for t in base]) for q in ("well", "k")); O = report(V, well, e, [c[:-4] for c in V if c.endswith("|for")]); O["answers Y, N, X"] = {c: [round(float(np.mean(np.array(x) == j)), 2) for j in range(3)] for c, x in X.items()}; print(O["answers Y, N, X"]); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/{mode}.json", "w"), indent=1)


if __name__ == "__main__": judge(*sys.argv[2:]) if sys.argv[1] == "judge" else main(*sys.argv[1:])
