"""Figures of the behavioural benchmark from results/behave (CPU).   python -m behave.figures MODEL  -> figures/behave_*_<model>.png"""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from shapes.figures import AQUA, BLUE, GRID, INK, ORANGE, SOFT
from .control import Curve
from .fit import level
from .items import CONCEPTS, HERE
from .run import folder, rated, short

GRAY = "#8a8a86"


def clean(a): a.grid(color=GRID, lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ("top", "right")]; a.tick_params(labelsize=8)


def save(f, n, model, note=None):
    if note: f.text(.01, .01, note, fontsize=7.8, color=SOFT)
    f.tight_layout(rect=(0, .05 if note else 0, 1, 1)); p = f"{HERE}/figures/behave_{n}_{short(model)}.png"; f.savefig(p, dpi=150); plt.close(f); print(p)


def asked(model, O):
    """requested against realised degree, final split"""
    f, A = plt.subplots(1, 4, figsize=(11.5, 3.3), sharey=True); M = [(O["open"], BLUE, "fixed strength (open loop)"), (O["feedback"], ORANGE, "corrected while writing (feedback)")]; y0 = {c: np.mean([level(r["y"]) for r in rated(model, "final") if r["method"] == "none" and r["concept"] == c and r["y"] is not None]) for c in CONCEPTS}
    for a, c in zip(A, CONCEPTS):
        a.plot([0, 9], [0, 9], color=GRAY, lw=1, ls="--", zorder=1); a.axhline(y0[c], color=GRAY, lw=1, ls=":"); a.annotate("unsteered", (8.9, y0[c]), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=7.5, color=SOFT); R = rated(model, "final")
        for k, (m, col, lab) in enumerate(M):
            T = sorted({r["target"] for r in R if r["method"] == m}); q = [[level(r["y"]) for r in R if r["method"] == m and r["concept"] == c and r["target"] == t and r["y"] is not None] for t in T]; a.errorbar(np.array(T) + (k - .5) * .25, [np.mean(v) for v in q], yerr=[1.96 * np.std(v) / max(1, len(v) / 2) ** .5 for v in q], color=col, lw=2, marker="o", ms=5, mec="white", label=lab)
        a.set_title(c, loc="left", fontsize=10); a.set_xlabel("requested degree", fontsize=8.5); a.set_xlim(0, 9); a.set_ylim(0, 9); clean(a)
    A[0].set_ylabel("degree the judge reads", fontsize=8.5); A[0].legend(frameon=False, fontsize=7.5, loc="lower right"); save(f, "asked", model, "Final split, 44 new sources per concept, two seeds. Bars: 95 % of the mean. Dashed: exactly what was asked.")


def curves(model):
    """calibration by starting level"""
    f, A = plt.subplots(1, 4, figsize=(11.5, 3.3), sharey=True); R = [r for r in rated(model, "calibrate") if r["method"] in ("curve", "none") and r["y"] is not None]
    for a, c in zip(A, CONCEPTS):
        Q = [r for r in R if r["concept"] == c]; mid = np.median([r["start"] for r in Q])
        for w, col, lab in ((lambda r: r["start"] <= mid, BLUE, "sources that start low"), (lambda r: r["start"] > mid, ORANGE, "sources that start high")): C = Curve([r["u"] for r in Q if w(r)], [level(r["y"]) for r in Q if w(r)]); a.plot(C.u, C.raw, "o", color=col, ms=4, mec="white"); a.plot(C.u, C.y, color=col, lw=2, label=lab)
        a.set_title(c, loc="left", fontsize=10); a.set_xlabel("strength (lengths of the vector)", fontsize=8.5); a.set_ylim(0, 9); clean(a)
    A[0].set_ylabel("degree the judge reads", fontsize=8.5); A[0].legend(frameon=False, fontsize=7.5, loc="upper left"); save(f, "curves", model, "Calibration split, 32 sources per concept. Dots: means, lines: monotone fit.")


def where(model):
    T = json.load(open(f"{folder(model, 'results')}/layers.json")); S = json.load(open(f"{HERE}/behave/settings_{short(model)}.json")); f, A = plt.subplots(1, 4, figsize=(11.5, 3.1), sharey=True)
    for a, c in zip(A, CONCEPTS):
        L = list(T[c]["layers"]); v = [T[c]["layers"][l]["span"] for l in L]; b = a.bar(range(len(L)), v, .62, color=[ORANGE if int(l) == S[c]["layer"] else BLUE for l in L]); [a.annotate(f"{x:.1f}", (r.get_x() + r.get_width() / 2, max(x, 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5, color=SOFT) for r, x in zip(b, v)]; a.set_xticks(range(len(L)), L); a.set_title(c, loc="left", fontsize=10); a.set_xlabel("writing at block", fontsize=8.5); clean(a)
    A[0].set_ylabel("range of degree reached (points)", fontsize=8.5); save(f, "layers", model, "Fit split. From the strongest push down to the strongest push up that stay within the damage limit. Orange: the block that was chosen.")


def false(model):
    P = json.load(open(f"{folder(model, 'results')}/parts.json")); S = json.load(open(f"{HERE}/behave/settings_{short(model)}.json")); f, A = plt.subplots(1, 2, figsize=(10, 3.4)); B = P["bins"]; X = range(len(B)); lab = [f"{a}" if b == a + 1 else f"{a}-{b - 1}" for a, b in zip(B, B[1:])] + [f"{B[-1]}+"]; col = (BLUE, ORANGE, AQUA, INK)
    for c, k in zip(CONCEPTS, col): v = P[c][str(S[c]["layer"])]; A[0].plot(X, [100 * x for x in v["false_by_length"]], color=k, lw=2, marker="o", ms=5, mec="white", label=c); A[1].plot(X, [100 * x for x in v["found_by_length_new"]], color=k, lw=2, marker="o", ms=5, mec="white", label=c)
    A[0].axhline(2, color=GRAY, ls="--", lw=1)
    for a, t in zip(A, ("One threshold (dashed: 2 % meant): opens where it should not, %", "Threshold by length (2 % false): finds the concept, %")): a.set_xticks(X, lab); a.set_xlabel("tokens of the sentence read so far", fontsize=8.5); a.set_title(t, loc="left", fontsize=9.5); a.set_ylim(bottom=0); clean(a)
    A[0].legend(frameon=False, fontsize=8); save(f, "gate", model, "Sentences of the fit part, settings left out in turn.")


PUT = {"curve, always open": (-7, 4, "right"), "curve+start, soft gate": (7, 5, "left"), "curve": (7, -10, "left"), "fb adjusted, stops": (-7, -11, "right"), "asked in words": (-7, -3, "right"), "fixed x2, old gate": (-7, 7, "right")}  # where a name goes, so that none lies on another


def cost(model, O):
    f, a = plt.subplots(figsize=(6.6, 4)); T = O["table"]
    for m, t in T.items(): col = ORANGE if m == O["feedback"] else BLUE if m == O["open"] else GRAY; a.plot(t["mean"]["damage"], t["mean"]["error"], "o", ms=9, color=col, mec="white"); a.annotate(m, (t["mean"]["damage"], t["mean"]["error"]), xytext=PUT.get(m, (7, 3, "left"))[:2], ha=PUT.get(m, (7, 3, "left"))[2], textcoords="offset points", fontsize=8, color=INK)
    a.set_xlabel("damage (facts, English, other traits; points of 9)", fontsize=8.5); a.set_ylabel("distance from the requested degree (points of 9)", fontsize=8.5); a.margins(x=.25, y=.15); clean(a); save(f, "cost", model, "Final split, mean of four concepts. Left and low is better. Orange and blue: the two that were compared.")


def leak(model, O):
    f, A = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True); v = max(O["leak"][m][c][o] for m in (O["open"], O["feedback"]) for c in CONCEPTS for o in O["leak"][m][c])
    from matplotlib.colors import LinearSegmentedColormap; cm = LinearSegmentedColormap.from_list("b", ["#f4f7fb", BLUE])
    for a, m in zip(A, (O["open"], O["feedback"])):
        Z = np.array([[O["leak"][m][c].get(o, np.nan) for o in CONCEPTS] for c in CONCEPTS]); a.imshow(Z, cmap=cm, vmin=0, vmax=v); a.set_xticks(range(4), [c[:6] + "." for c in CONCEPTS], fontsize=8); a.set_yticks(range(4), CONCEPTS, fontsize=8); a.set_title(m, loc="left", fontsize=9.5); a.set_xlabel("changed by (points of 9)", fontsize=8.5); [s.set_visible(False) for s in a.spines.values()]
        for i in range(4):
            for j in range(4):
                if i != j: a.annotate(f"{Z[i, j]:.1f}", (j, i), ha="center", va="center", fontsize=9, color="white" if Z[i, j] > .6 * v else INK)
    A[0].set_ylabel("steered", fontsize=8.5); save(f, "leak", model, f"Final split, change against the unsteered text of the same seed. Another seed alone, without steering: {np.mean(list(O['another seed, nothing done']['traits'].values())):.1f} points on average.")


def main(model):
    O = json.load(open(f"{folder(model, 'results')}/summary.json")); asked(model, O); curves(model); where(model); false(model); cost(model, O); leak(model, O)


if __name__ == "__main__": main(sys.argv[1])
