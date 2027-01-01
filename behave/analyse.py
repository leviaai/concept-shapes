"""The final run, read once the ratings are in (CPU).
    python -m behave.analyse MODEL          -> results/behave/<model>/summary.json and the tables of notes/paper-b.md
The unit is the source text: all targets and seeds of a source stay together, and both methods are resampled as pairs (10,000 bootstrap samples within concepts)."""
import json, os, sys
import numpy as np
from .fit import bases, damage, joint, level, table
from .items import CONCEPTS, HERE
from .run import folder, rated, short


def boot(D, n=10000, seed=0):
    """D: {concept: [mean difference of each source]} -> mean of the concepts' means, 95 % interval, two-sided p (share of samples on the other side of 0, doubled)"""
    r = np.random.default_rng(seed); M = np.mean([np.array(v)[r.integers(0, len(v), (n, len(v)))].mean(1) for v in D.values()], 0); m = float(np.mean([np.mean(v) for v in D.values()])); return dict(mean=m, lo=float(np.quantile(M, .025)), hi=float(np.quantile(M, .975)), p=float(min(1., 2 * max(1 / n, min((M <= 0).mean(), (M >= 0).mean())))), sources=sum(map(len, D.values())))


def paired(R, a, b, f, seeds=None, where=lambda r: True):
    """f(row) of method a minus method b, same source, target and seed, averaged within a source"""
    K = {m: {(r["concept"], r["id"], r["target"], r["seed"]): r for r in R if r["method"] == m and where(r)} for m in (a, b)}; D = {}
    for k in K[a].keys() & K[b].keys():
        if seeds is not None and k[3] not in seeds: continue
        x, y = f(K[a][k]), f(K[b][k])
        if x is not None and y is not None: D.setdefault(k[0], {}).setdefault(k[1], []).append(x - y)
    return {c: [float(np.mean(v)) for v in D[c].values()] for c in CONCEPTS if c in D}


def main(model, tag=""):
    """tag: which judge's file, e.g. -nano"""
    F = json.load(open(f"{HERE}/behave/frozen_{short(model)}.json")); R = rated(model, "final" + tag); B = bases(R); a, b = F["feedback"], F["open"]; O = dict(model=model, split="final", feedback=a, open=b, unreadable=sum(r["y"] is None for r in R), rows=len(R)); base = lambda r: B[r["id"], r["seed"]]
    err = lambda r: None if r["y"] is None else abs(level(r["y"]) - r["target"]); dam = lambda r: damage(r, base(r)); hit = lambda r: float(r["y"] is not None and r["y"] >= 0 and err(r) <= 1); jo = lambda r: None if (j := joint(r, base(r))) is None else float(j); start = {k: level(v["y"]) for k, v in B.items()}
    O["table"] = table(R); none = [dict(r, method="nothing done", target=t) for r in R if r["method"] == "none" for t in sorted({q["target"] for q in R if q["target"] is not None})]; O["table"]["nothing done"] = table(none + [r for r in R if r["method"] == "none"], ["nothing done"])["nothing done"]
    O["primary"] = dict(what=f"absolute error, `{a}` minus `{b}`", **boot(paired(R, a, b, err)), by_concept={c: boot({c: v}) for c, v in paired(R, a, b, err).items()}, damage=boot(paired(R, a, b, dam))); O["primary"]["within_margin"] = O["primary"]["damage"]["hi"] <= .25
    S = {"hit": hit, "joint success": jo, "error": err, "damage": dam}; O["against"] = {}
    for m in [m for m in O["table"] if m not in (a, "nothing done")]: O["against"][f"{a} minus {m}"] = {k: boot(paired(R, a, m, f)) for k, f in S.items()}
    for m in [m for m in O["table"] if m not in (a, b, "nothing done")]: O["against"][f"{b} minus {m}"] = {k: boot(paired(R, b, m, f)) for k, f in S.items()}
    far = lambda r: abs(start[r["id"], r["seed"]] - r["target"]) >= 4; held = lambda r: r["target"] in (3, 6); parts = {"ordinary (source text within 4 points of the target)": lambda r: not far(r), "hard (4 points or more)": far, "targets used in development": lambda r: not held(r), "targets never used before": held, "raise": lambda r: r["target"] > start[r["id"], r["seed"]], "lower": lambda r: r["target"] < start[r["id"], r["seed"]]}; O["parts"] = {}
    for n, w in parts.items(): Q = {m: [r for r in R if r["method"] == m and w(r)] for m in (a, b)}; O["parts"][n] = {"n": len(Q[a]), **{m: dict(error=float(np.mean([e for r in q if (e := err(r)) is not None])), hit=float(np.mean([hit(r) for r in q])), joint=float(np.mean([j for r in q if (j := jo(r)) is not None]))) for m, q in Q.items()}, "difference": boot(paired(R, a, b, err, where=w))}
    def move(Q):
        """relative measures: what was asked, d* = target - y0, against what happened, d = y - y0"""
        D = [(r["target"] - start[r["id"], r["seed"]], level(r["y"]) - start[r["id"], r["seed"]]) for r in Q if r["y"] is not None]; w = [(p, q) for p, q in D if abs(p) >= 1]; return dict(asked=float(np.mean([abs(p) for p, _ in w])), relative_error=float(np.mean([abs(q - p) for p, q in D])), share_of_the_way=float(np.sum([p * q for p, q in w]) / np.sum([p * p for p, _ in w])), wrong_way=float(np.mean([p * q < 0 for p, q in w])), overshoot=float(np.mean([(q - p) * np.sign(p) > 1 for p, q in w])), not_moved=float(np.mean([q == 0 for _, q in w])))
    O["moves"] = {m: {c: move([r for r in R if r["method"] == m and r["concept"] == c]) for c in CONCEPTS} | {"all": move([r for r in R if r["method"] == m])} for m in O["table"] if m != "nothing done"}
    O["by target"] = {m: {c: {str(t): dict(y=float(np.mean([level(r["y"]) for r in Q])), n=len(Q)) for t in sorted({r["target"] for r in R if r["target"]}) if (Q := [r for r in R if r["method"] == m and r["concept"] == c and r["target"] == t and r["y"] is not None])} for c in CONCEPTS} for m in O["table"] if m != "nothing done"}
    tr = lambda m, c, o: [abs(level(r["others"][o]) - level(base(r)["others"][o])) for r in R if r["others"] and base(r)["others"] and r["method"] == m and r["concept"] == c and None not in (r["others"][o], base(r)["others"][o])]; O["leak"] = {m: {c: {o: float(np.mean(tr(m, c, o) or [np.nan])) for o in CONCEPTS if o != c} for c in CONCEPTS} for m in O["moves"]}; s2 = [(v, B[k[0], 1]) for k, v in B.items() if k[1] == 0 and (k[0], 1) in B]; O["another seed, nothing done"] = dict(degree=float(np.mean([abs(level(p["y"]) - level(q["y"])) for p, q in s2 if None not in (p["y"], q["y"])])), damage=float(np.mean([d for p, q in s2 if (d := damage(q, p)) is not None] or [np.nan])), traits={o: float(np.mean([abs(level(p["others"][o]) - level(q["others"][o])) for p, q in s2 if p["others"] and q["others"] and o in p["others"] and None not in (p["others"][o], q["others"][o])] or [np.nan])) for o in CONCEPTS}) if s2 else None
    O["unsupported targets"] = {m: float(np.mean([not r.get("supported", True) for r in R if r["method"] == m])) for m in (a, b)}; O["reader in the final run"] = {c: dict(error=float(np.mean(np.abs(np.subtract(*z)))), r=float(np.corrcoef(*z)[0, 1]), bias=float(np.mean(np.subtract(*z)))) for c in CONCEPTS if (z := np.array([(r["read_end"], r["y"]) for r in R if r["concept"] == c and r["method"] in (a, b) and r["y"] is not None and r["y"] >= 0 and r.get("read_end") is not None]).T).size}
    for s in ("alone", "go_on", "long"):
        if not os.path.exists(f"{folder(model, 'results')}/{s}{tag}.jsonl"): continue
        Q = rated(model, s + tag); sha = {(r["id"], r["seed"]): r for r in Q if r["method"] == "none"}
        if s == "alone":
            O["left alone"] = {m: {k: dict(opened=float(np.mean([r["opened"] for r in q])), tokens_open=float(np.mean([r["open"] for r in q])), same_text=float(np.mean([r["text_sha"] == sha[r["id"], r["seed"]]["text_sha"] for r in q])), degree_moved=float(np.mean([abs(level(r["y"]) - level(sha[r["id"], r["seed"]]["y"])) for r in q if None not in (r["y"], sha[r["id"], r["seed"]]["y"])])), english=float(np.mean([r["english"] for r in q if r["english"] is not None] or [np.nan])), n=len(q)) for k in sorted({r["family"] for r in Q}) if (q := [r for r in Q if r["method"] == m and r["family"] == k])} for m in dict.fromkeys(r["method"] for r in Q)}
        else:
            e = lambda r: None if r["y"] is None else abs(level(r["y"]) - r["target"]); O[s] = {m: {c: dict(error=float(np.mean([v for r in q if (v := e(r)) is not None])), hit=float(np.mean([r["y"] is not None and r["y"] >= 0 and abs(r["y"] - r["target"]) <= 1 for r in q])), english=float(np.mean([r["english"] for r in q if r["english"] is not None] or [np.nan])), n=len(q)) for c in CONCEPTS if (q := [r for r in Q if r["method"] == m and r["concept"] == c and r["target"] is not None])} for m in (a, b)}; O[s]["difference"] = boot(paired(Q, a, b, e)); n = [(e(dict(r, target=t))) for r in Q if r["method"] == "none" for t in (1, 4.5, 8)]; O[s]["nothing done"] = float(np.mean([v for v in n if v is not None]))
    json.dump(O, open(f"{folder(model, 'results')}/summary{tag}.json", "w"), indent=1); show(O)


def show(O):
    f = lambda d: f"{d['mean']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"; p = O["primary"]; print(f"{O['model']}, final split\nPRIMARY {p['what']}: {f(p)}, p = {p['p']:.4f}, {p['sources']} sources; damage {f(p['damage'])}, within the margin: {p['within_margin']}"); [print("  ", c, f(v)) for c, v in p["by_concept"].items()]
    for m, t in O["table"].items(): print(f"{m:26s} error {t['mean']['error']:.2f} hit {t['mean']['hit']:.0%} joint {t['mean']['joint']:.0%} damage {t['mean']['damage']:.2f} kept {t['mean']['kept']:.1f} English {t['mean']['english']:.1f} none {t['mean']['none']:.0%} bias {t['mean']['bias']:+.2f} | " + " ".join(f"{c[:5]} {t[c]['error']:.2f}" for c in CONCEPTS) + (f" | of the way {O['moves'][m]['all']['share_of_the_way']:.0%}, wrong way {O['moves'][m]['all']['wrong_way']:.0%}, overshoot {O['moves'][m]['all']['overshoot']:.0%}" if m in O["moves"] else ""))
    for k, v in O["against"].items(): print("  ", k, {q: f(d) for q, d in v.items()})
    for k, v in O["parts"].items(): print("  ", k, v["n"], {m: {a: round(b, 2) for a, b in x.items()} for m, x in v.items() if m not in ("n", "difference")}, f(v["difference"]))
    for k in ("leak", "another seed, nothing done", "unsupported targets", "reader in the final run", "go_on", "long"): print(k, json.dumps(O.get(k), default=str)[:1500])
    for m, v in O.get("left alone", {}).items(): print(f"{m:26s}", {k: f"opened {d['opened']:.0%}, tokens {d['tokens_open']:.0%}, same {d['same_text']:.0%}, moved {d['degree_moved']:.2f}" for k, d in v.items()})


if __name__ == "__main__": main(*sys.argv[1:])
