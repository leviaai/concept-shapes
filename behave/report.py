"""Markdown tables for notes/paper-b.md, straight from the saved results, so that no number is copied by hand (CPU).
    python -m behave.report MODEL [TAG]"""
import json, os, sys
from .items import CONCEPTS
from .run import folder

p0 = lambda x: f"{100 * x:.0f}"
ci = lambda d, s=1, n=2: f"{s * d['mean']:+.{n}f} ({s * d['lo']:+.{n}f} to {s * d['hi']:+.{n}f})"


def final(O):
    T, a, b = O["table"], O["feedback"], O["open"]; P = O["primary"]; print(f"**Final split, {O['model']}**, {P['sources']} sources. Compared: `{a}` against `{b}`.\n\n| `{a}` minus `{b}` | error, points (95 %) | sources |\n|---|---|---|\n| all four | {ci(P)} | {P['sources']} |"); [print(f"| {c} | {ci(v)} | {v['sources']} |") for c, v in P["by_concept"].items()]
    print(f"\nDamage of the same pair: {ci(P['damage'])}; within the margin of .25: {'yes' if P['within_margin'] else 'no'}.\n\n| Method | error | within 1 point, % | all conditions met, % | damage | facts kept | English | says nothing, % | of the way, % | overshoot, % |\n|---|---|---|---|---|---|---|---|---|---|")
    for m, t in T.items(): t = t["mean"]; v = O["moves"].get(m, {}).get("all"); print(f"| {m} | {t['error']:.2f} | {p0(t['hit'])} | {p0(t['joint'])} | {t['damage']:.2f} | {t['kept']:.1f} | {t['english']:.1f} | {p0(t['none'])} | {p0(v['share_of_the_way']) if v else '-'} | {p0(v['overshoot']) if v else '-'} |")
    print(f"\n| Part of the final split | rows | `{a}` error / hit % | `{b}` error / hit % | difference |\n|---|---|---|---|---|"); [print(f"| {k} | {v['n']} | {v[a]['error']:.2f} / {p0(v[a]['hit'])} | {v[b]['error']:.2f} / {p0(v[b]['hit'])} | {ci(v['difference'])} |") for k, v in O["parts"].items()]
    print("\n| Method | " + " | ".join(CONCEPTS) + " |\n|---|---|---|---|---|"); [print(f"| {m} | " + " | ".join(f"{t[c]['error']:.2f} ({p0(t[c]['none'])} % silent)" for c in CONCEPTS) + " |") for m, t in T.items()]
    for k, v in O["against"].items(): print(f"- {k}: error {ci(v['error'])}, damage {ci(v['damage'])}, all conditions met {ci(v['joint success'])}")


def gates(G):
    """calibration: the same strength through different gates"""
    print("\n| Concept, strength | " + " | ".join(("natural", "always", "old threshold", "random", "frozen")) + " |\n|---|---|---|---|---|---|")
    for c in CONCEPTS:
        g = G[c]["gates"]; f = lambda d: "-" if d is None else f"{d['y']:.1f}, open {p0(d['open'])} %" + (f", damage {d['damage']:.2f}" if "damage" in d else "")
        for u in sorted({k.split()[-1] for k in g if k.startswith("gate")}, key=float): print(f"| {c} {u} | " + " | ".join(f(g.get(k)) for k in (f"curve {u}", f"gate always {u}", f"gate old {u}", f"gate random {u}", f"gate frozen {u}")) + " |")


if __name__ == "__main__":
    d, t = folder(sys.argv[1], "results"), sys.argv[2] if len(sys.argv) > 2 else ""
    if os.path.exists(f"{d}/curves.json"): gates(json.load(open(f"{d}/curves.json")))
    if os.path.exists(f"{d}/summary{t}.json"): final(json.load(open(f"{d}/summary{t}.json")))
