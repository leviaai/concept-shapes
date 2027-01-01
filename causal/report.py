"""Tables of results/causal/ as markdown, for the note. Prints only what has been run: a missing file is named as not run.
    python -m causal.report"""
import json, os
import numpy as np
from behave.items import CONCEPTS
from shapes.record import HERE

M = ("Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct"); got = lambda n: json.load(open(p)) if os.path.exists(p := f"{HERE}/results/causal/{n}.json") else None; f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"


def rows(head, R): print("| " + " | ".join(head) + " |\n|" + "---|" * len(head)); [print("| " + " | ".join(map(str, r)) + " |") for r in R]; print()


def swaps(m, D):
    C = [c for c in D if isinstance(D[c], dict)]; K = list(D[C[0]]); mean = lambda g: f(np.mean([g(D[c]) for c in C]))
    rows(["edit", "reach", "name and city kept too", "best part up to 1", "best part from 2", "chosen parts"], [[k, mean(lambda d: d[k]["reach"]), mean(lambda d: d[k]["clean"]), mean(lambda d: d[k]["up_to_1"]["clean"]), mean(lambda d: d[k]["from_2"]["clean"]), ", ".join(f"{d[k]['part']:g}" for d in (D[c] for c in C))] for k in K])


def halfway(m, D): C = [c for c in D if isinstance(D[c], dict)]; rows(["concept", "edit", "+1", "+2", "+3 (fitted)", "-3"], [[c, k, *(f(D[c][k].get(s)) for s in ("+1", "+2", "+3", "-3"))] for c in C for k in D[c] if k != "maps"])


def levers(m, D):
    F = list(D["efficiency"]["mean"]); rows(["direction", *F], [[k, *(f"{v[x]['points_per_root_nat']:.1f} (leak {v[x]['leak_per_point']:.2f})" for x in F)] for k, v in D["efficiency"].items()]); rows(["control left when four answers are held", *F], [[k, *(f"{v[x]['part']:.0%}" for x in F)] for k, v in D["retained"].items()]); K = list(dict.fromkeys(k for x in F for k in D["edits"].get(x, {})))
    rows(["edit at full size", "traits that reached the goal", "moved", "leak", "worst", "name kept", "KL"], [[k, f"{sum(D['edits'][x][k]['reached'] for x in F if k in D['edits'][x])} of {len(F)}", *(f(np.mean([D["edits"][x][k][q] for x in F if k in D["edits"][x]])) for q in ("moved", "leak", "worst", "name", "kl"))] for k in K])


def cost(m, D): rows(["limit forecast from", "typical factor", "a quarter off by more than", "r"], [[k, f(v["median_factor"]), f(v["worst_quarter"]), f(v["r"])] for k, v in D["limits"]["ways"].items()]); rows(["concept", "push", "event", "p", "q", "nats spent", "least"], [[c, k, v["event"], f(v["p"]), f(v["q"]), f(v["nats"], 1), f(v["least"])] for c in CONCEPTS for k, v in D["price"][c].items() if v["q"] - v["p"] > .1])


def forecast(m, D):
    for part in ("calibration", "development"):
        K = [k for k in D[CONCEPTS[0]]["at"]["8"][part]]
        if K: print(part); rows(["concept", "tokens", *K], [[c, k, *(f(v[part][x]) for x in K)] for c in CONCEPTS for k, v in D[c]["at"].items()])


def verdict(m, D): print("slopes on (verdict, evidence):", D["slopes_on_verdict_and_evidence"], "| not reached:", D["not_reached"]); rows(["direction", "layer", "own answer", "other answer", "ear for facts", "random own", "random other"], [[k, v["layer"], *(f(v[x]) for x in ("own", "other", "ear", "random_own", "random_other"))] for k, v in D.items() if isinstance(v, dict) and "ear" in v])


def methods(m, D): rows(["method", "n", "error", *CONCEPTS, "within 1", "damage", "joint", "error against " + D["reference"]], [[k, v["n"], f(v["mean_error"]), *(f(v["error"][c]) for c in CONCEPTS), f"{v['hit']:.0%}", f(v["damage"]), f(v["joint"]), "{error:+.2f} [{low:+.2f}, {high:+.2f}]".format(**v["against_reference"])] for k, v in sorted(D["methods"].items(), key=lambda q: q[1]["mean_error"])])


if __name__ == "__main__":
    for m in M:
        for n, g in dict(swaps=swaps, halfway=halfway, levers=levers, cost=cost, forecast=forecast, verdict=verdict).items():
            print(f"\n### {n}, {m}\n"); D = got(f"{n}_{m}"); g(m, D) if D else print("not run")
        for s in ("develop", "distil"):
            if D := got(f"{m}/table_{s}"): print(f"\n### other routes, {s}, {m}\n"); methods(m, D)
