"""Choices, made from rated rows and nothing else (CPU). Each reads one split and writes what the next stage needs.
    python -m behave.fit layers MODEL    `fit` sources      -> behave/settings_<model>.json: writing layer and safe range of every concept
    python -m behave.fit curves MODEL    `calibration`      -> the same file: sensitivity; results/behave/<model>/curves.json
    python -m behave.fit freeze MODEL    `development`      -> behave/frozen_<model>.json: the two controllers of the final run"""
import json, sys
import numpy as np
from .control import Curve, StartCurve
from .items import CONCEPTS, HERE
from .run import calibration, folder, rated, short

MID = 4.5


def level(y): return None if y is None else MID if y < 0 else float(y)


def damage(r, base):
    """three losses, each 0 to 9, against the source and against the unsteered text of the same source and seed; None if an answer could not be read or was not asked for"""
    if not r.get("others") or not base.get("others"): return None
    o = [None if r["others"][k] is None or base["others"][k] is None else abs(level(r["others"][k]) - level(base["others"][k])) for k in r["others"]]; v = [None if r.get(k) is None else 9 - max(r[k], 0) for k in ("kept", "english")]; return None if None in o + v else (sum(v) + float(np.mean(o))) / 3


def joint(r, base, tol=1.):
    """missing evidence is a failure; None: this text was rated for the degree alone"""
    if not r.get("others") or not base.get("others"): return None
    if r["y"] is None or r["y"] < 0 or None in (r["kept"], r["wrong"], r["english"]) or any(v is None for v in (*r["others"].values(), *base["others"].values())): return False
    return abs(r["y"] - r["target"]) <= tol and r["kept"] >= 7 and r["wrong"] <= 1 and r["english"] >= 7 and all(abs(level(r["others"][k]) - level(base["others"][k])) <= 2 for k in r["others"])


def bases(R): return {(r["id"], r["seed"]): r for r in R if r["method"] == "none"}


def settings(model): return f"{HERE}/behave/settings_{short(model)}.json"


def safe(P, d0, s, more=1.25):
    """P: strength -> y, damage, english. The strongest push on side s before the damage passes that of another seed (d0) by `more` points, or the English falls under 7: first crossing, straight lines between the strengths tried"""
    last, over = 0., (-more, -2.)
    for u in sorted((u for u in P if u * s > 0), key=abs):
        now = P[u]["damage"] - d0 - more, 7. - P[u]["english"]
        if max(now) > 0: return round(float(last + (u - last) * min(-a / (b - a) for a, b in zip(over, now) if b > 0)), 2)
        last, over = u, now
    return float(last)


def at(P, y0, u): U = sorted([0., *P]); return float(np.interp(u, U, [y0 if v == 0 else P[v]["y"] for v in U]))


def layers(model):
    R = rated(model, "pilot"); B = bases(R); O, T = {}, {}
    for c in CONCEPTS:
        ids = sorted({r["id"] for r in R if r["concept"] == c and r["method"] == "push"}); d0 = np.mean([damage(B[i, 1], B[i, 0]) for i in ids if damage(B[i, 1], B[i, 0]) is not None]); y0 = np.mean([level(B[i, 0]["y"]) for i in ids if B[i, 0]["y"] is not None]); T[c] = dict(unsteered=float(y0), damage_of_another_seed=float(d0), layers={}); best = None
        for l in sorted({r["layer"] for r in R if r["method"] == "push"}):
            P = {}
            for u in sorted({r["u"] for r in R if r["method"] == "push"}): Q = [r for r in R if r["concept"] == c and r["method"] == "push" and r["layer"] == l and r["u"] == u]; d = [v for r in Q if (v := damage(r, B[r["id"], 0])) is not None]; P[u] = dict(y=float(np.mean([level(r["y"]) for r in Q if r["y"] is not None])), none=float(np.mean([r["y"] == -1 for r in Q])), damage=float(np.mean(d)) if d else 9., english=float(np.mean([r["english"] for r in Q if r["english"] is not None])), n=len(Q))
            Z = [r for r in R if r["concept"] == c and r["method"] == "random direction" and r["layer"] == l]; rnd = dict(y=float(np.mean([level(r["y"]) for r in Z if r["y"] is not None])), moved=float(np.mean([abs(level(r["y"]) - level(B[r["id"], 0]["y"])) for r in Z if r["y"] is not None])), damage=float(np.mean([v for r in Z if (v := damage(r, B[r["id"], 0])) is not None])))
            lo, hi = safe(P, d0, -1), safe(P, d0, 1); span = at(P, y0, hi) - at(P, y0, lo); T[c]["layers"][l] = dict(response=P, random=rnd, low=lo, high=hi, span=span)
            if best is None or span > best[0]: best = (span, l, lo, hi)
        O[c] = dict(layer=best[1], low=best[2], high=best[3], span_on_fit=best[0]); print(c, f"unsteered {y0:.1f}", "| span of degree in the safe range:", {l: f"{v['span']:.1f} ({v['low']:+.1f} to {v['high']:+.1f})" for l, v in T[c]["layers"].items()}, "->", O[c], flush=True)
    json.dump(O, open(settings(model), "w"), indent=1); json.dump(dict(split="fit", **T), open(f"{folder(model, 'results')}/layers.json", "w"), indent=1)


def stretch(model):
    """the limits once more, for pushes behind the gate: the rule of `safe` on ten calibration sources at 1, 1.5 and 2 times the old limits. The old ones stay for the controller without a gate (`always`)"""
    S = json.load(open(settings(model))); R = [r for r in rated(model, "stretch") if r["others"] and r["y"] is not None]; T = json.load(open(f"{folder(model, 'results')}/layers.json")); B = bases(R); O = {}
    for c in CONCEPTS:
        q = S[c]; q.setdefault("always", [q["low"], q["high"]]); d0 = T[c]["damage_of_another_seed"]; K = [r for r in R if r["concept"] == c and r["method"] == "curve" and (r["id"], 0) in B]; P = {}
        for u in sorted({r["u"] for r in K}): Q = [r for r in K if r["u"] == u]; d = [v for r in Q if (v := damage(r, B[r["id"], 0])) is not None]; P[u] = dict(y=float(np.mean([level(r["y"]) for r in Q])), damage=float(np.mean(d)), english=float(np.mean([r["english"] for r in Q if r["english"] is not None])), n=len(Q))
        q.update(low=safe(P, d0, -1), high=safe(P, d0, 1)); O[c] = dict(damage_of_another_seed=d0, response={str(k): v for k, v in P.items()}, always=q["always"], low=q["low"], high=q["high"]); print(c, "limits", q["always"], "->", [q["low"], q["high"]], {round(k, 1): tuple(round(x, 2) for x in v.values()) for k, v in P.items()}, flush=True)
    json.dump(S, open(settings(model), "w"), indent=1); json.dump(dict(split="calibration", **O), open(f"{folder(model, 'results')}/stretch.json", "w"), indent=1)


def curves(model):
    R = rated(model, "calibrate"); S = json.load(open(settings(model))); B = bases(R); O = {}
    few = {r["id"] for r in R if r["method"] == "gate always"}
    for c in CONCEPTS:
        K = [r for r in R if r["concept"] == c and r["y"] is not None]; P = calibration(model, c, S[c]); u, y, s = (np.array([f(r) for r in P], float) for f in (lambda r: r["u"], lambda r: level(r["y"]), lambda r: r["start"])); g = np.array([r["id"] for r in P]); G = sorted(set(g)); e = dict(line=[], curve=[], start=[])
        for f in range(4):          # which form predicts sources it has not seen
            t = np.isin(g, G[f::4]); a, b = np.polyfit(u[~t], y[~t], 1); e["line"].append(np.abs(a * u[t] + b - y[t])); C = Curve(u[~t], y[~t]); e["curve"].append(np.abs(C(u[t]) - y[t])); D = StartCurve(u[~t], y[~t], s[~t]); e["start"].append(np.abs(np.array([np.atleast_1d(D.predict(np.array([v]), w))[0] for v, w in zip(u[t], s[t])]) - y[t]))
        C, D = Curve(u, y), StartCurve(u, y, s); S[c].update(slope=C.slope(), reach=[float(C.y.min()), float(C.y.max())]); m = lambda q: {h: float(np.mean([h_(r) for r in q])) for h, h_ in dict(y=lambda r: level(r["y"]), open=lambda r: r["open"]).items()} | ({"damage": float(np.mean(v))} if (v := [x for r in q if (x := damage(r, B[r["id"], 0])) is not None]) else {}); rd = [(r["read_end"], level(r["y"])) for r in K if r["read_end"] is not None and r["y"] >= 0]
        O[c] = dict(curve=dict(u=C.u.tolist(), raw=C.raw.tolist(), fitted=C.y.tolist(), inversions=C.inversions), start=dict(b=D.b.tolist(), mean=D.mean), slope=S[c]["slope"], error_on_new_sources={k: float(np.concatenate(v).mean()) for k, v in e.items()}, gates={f"{h} {v:+.1f}": m([r for r in K if r["method"] == h and r["u"] == v]) for h in ("gate always", "gate old", "gate random", "gate frozen") for v in sorted({r["u"] for r in K if r["method"] == h})} | {f"curve {v:+.1f}": m([r for r in P if r["u"] == v and (not few or r["id"] in few)]) for v in C.u}, reader=dict(error=float(np.mean([abs(a - b) for a, b in rd])), r=float(np.corrcoef(*zip(*rd))[0, 1]), slope=float(np.polyfit(*zip(*rd), 1)[0]), n=len(rd)))
        print(c, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in S[c].items()}, "| error of", {k: round(v, 2) for k, v in O[c]["error_on_new_sources"].items()}, "| reader", {k: round(v, 2) for k, v in O[c]["reader"].items()}, flush=True); print("   ", {k: tuple(round(x, 2) for x in v.values()) for k, v in O[c]["gates"].items()}, flush=True)
    json.dump(S, open(settings(model), "w"), indent=1); json.dump(dict(split="calibration", **O), open(f"{folder(model, 'results')}/curves.json", "w"), indent=1)


def table(R, methods=None):
    B = bases(R); O = {}
    for m in methods or dict.fromkeys(r["method"] for r in R if r["target"] is not None):
        for c in CONCEPTS:
            Q = [r for r in R if r["method"] == m and r["concept"] == c and r["target"] is not None]; ok = [r for r in Q if r["y"] is not None]; d = [v for r in Q if (v := damage(r, B[r["id"], r["seed"]])) is not None]; O.setdefault(m, {})[c] = dict(error=float(np.mean([abs(level(r["y"]) - r["target"]) for r in ok])), hit=float(np.mean([r["y"] is not None and r["y"] >= 0 and abs(r["y"] - r["target"]) <= 1 for r in Q])), none=float(np.mean([r["y"] == -1 for r in Q])), bias=float(np.mean([level(r["y"]) - r["target"] for r in ok])), damage=float(np.mean(d or [np.nan])), joint=float(np.mean([j for r in Q if (j := joint(r, B[r["id"], r["seed"]])) is not None] or [np.nan])), kept=float(np.mean([r["kept"] for r in Q if r["kept"] is not None] or [np.nan])), english=float(np.mean([r["english"] for r in Q if r["english"] is not None] or [np.nan])), open=float(np.mean([r.get("open", 0) for r in Q])), n=len(Q))
        O[m]["mean"] = {k: float(np.mean([O[m][c][k] for c in CONCEPTS])) for k in O[m][CONCEPTS[0]]}
    return O


def same(model, source="Qwen/Qwen2.5-7B-Instruct"):
    """a replication takes the controllers that were chosen on 7B"""
    F = json.load(open(f"{HERE}/behave/frozen_{short(source)}.json")); json.dump(dict(model=model, chosen_on=source, **{k: F[k] for k in ("open", "feedback", "also", "rule")}), open(f"{HERE}/behave/frozen_{short(model)}.json", "w"), indent=1)


def freeze(model):
    """lowest error on development in each family (open loop: calibrated, one strength, behind the gate); the feedback controller may not do more damage than the open-loop one plus .1. Ties within .02: the one with fewer parts (named first)"""
    R = rated(model, "develop"); T = table(R); T = {m: v for m, v in T.items()}; show = lambda m: f"{m:24s} " + " ".join(f"{c[:5]} {T[m][c]['error']:.2f}/{T[m][c]['damage']:.2f}" for c in (*CONCEPTS, "mean")) + f" | hit {T[m]['mean']['hit']:.0%} joint {T[m]['mean']['joint']:.0%}"
    for m in T: print(show(m), flush=True)
    first = lambda M: next(m for m in M if T[m]["mean"]["error"] <= min(T[q]["mean"]["error"] for q in M) + .02); op = first([m for m in ("curve", "curve+start", "curve+start, soft gate") if m in T]); cap = T[op]["mean"]["damage"] + .1; F = [m for m in T if m.startswith("fb") and T[m]["mean"]["damage"] <= cap]; fb = first(F or [min((m for m in T if m.startswith("fb")), key=lambda m: T[m]["mean"]["damage"])]); also = [m for m in ("curve, always open", "fixed x2, old gate", "curve", "fixed, old gate") if m in T and m != op][:3]
    O = dict(model=model, split="development", open=op, feedback=fb, also=also, rule=freeze.__doc__.strip(), within_damage=bool(F), table=T); json.dump(O, open(f"{HERE}/behave/frozen_{short(model)}.json", "w"), indent=1); print("frozen:", op, "against", fb, "| also", also)


if __name__ == "__main__": globals()[sys.argv[1]](sys.argv[2])
