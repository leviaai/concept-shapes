"""python -m shapes.figures   -> figures/*.png, from data/ (shapes) and results/ (growth, steering)"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .concepts import BY_NAME
from .geometry import components, gram, halves, readers
from .record import DATA, HERE

INK, SOFT, GRID, BASE, BLUE, ORANGE, AQUA = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "font.family": "DejaVu Sans"})


def unseen(model, name, depth=.6, place=0):
    """every value where a readout puts it that was fitted WITHOUT that value; and where it belongs"""
    Z = np.load(f"{DATA}/{model}.npz"); c = BY_NAME[name]; i = int(np.argmin(np.abs(Z["layers"] - depth))); H = halves(gram(Z[name][:, :, place, i]), 10, np.random.default_rng(0)); D = components(c.coord, c.period, c.cyclic or c.kind == "control")
    F = D["ring"] if "ring" in D and (c.cyclic or c.kind == "control") else np.concatenate([D["line"], D["bend"]], 1); return np.mean([readers(*h) @ F for h in H], 0), F, c


def shapes():
    fig, ax = plt.subplots(2, 4, figsize=(12, 6.4))
    for r, (m, title) in enumerate((("Qwen2.5-7B-Instruct", "Qwen2.5 7B"), ("Mistral-5-Nano", "Mistral 5 Nano 95B"))):
        for a, (n, what) in zip(ax[r], (("month", "Months: ring"), ("emotion wheel", "Emotions: ring"), ("happiness", "Happiness: arc"), ("animals (control)", "Animals: no order (control)"))):
            P, F, c = unseen(m, n); o = np.argsort(c.coord); q = np.r_[o, o[0]] if c.cyclic or c.kind == "control" else o
            a.plot(*F[q].T, color=BASE, lw=1, zorder=1); a.plot(*P[q].T, color=BLUE, lw=1, alpha=.35, zorder=2); a.scatter(*P.T, s=30, color=BLUE, edgecolor="white", lw=1, zorder=3)
            for (x, y), v in zip(P, c.values): a.annotate(v[:3] if n == "month" else v, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK)
            a.set_xticks([]); a.set_yticks([]); a.margins(.17); a.set_aspect("equal", "datalim"); a.set_title(f"{title}\n{what}", loc="left", fontsize=9)
    fig.text(.01, .01, "Blue: where the model's state puts each word, read by a readout that was fitted without that word. Grey: where it belongs. State at the word, 60 % of the depth.", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(f"{HERE}/figures/shapes.png"); plt.close(fig)


def growth():
    G = json.load(open(f"{HERE}/results/growth.json")); S = [.494, 1.54, 3.09, 7.62, 14.8]; fig, ax = plt.subplots(1, 4, figsize=(12, 3.1), sharex=True)
    for a, (n, k, t) in zip(ax, (("number", "bend", "Numbers: bend grows"), ("age", "bend", "Ages: bend grows"), ("temperature", "line", "Temperature: line appears"), ("quality", "line", "Quality: line fades"))):
        for name, comp, col, lab in ((n, k, BLUE, k), ("animals (control)", k, BASE, "control")):
            v = list(G[name][comp]["sizes"].values()); y = [x["mid"] for x in v]; a.fill_between(S, [x["lo"] for x in v], [x["hi"] for x in v], color=col, alpha=.2, lw=0); a.plot(S, y, color=col, lw=2, marker="o", ms=5, mec="white"); a.annotate(lab, (S[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=SOFT, fontsize=8)
        a.set_xscale("log"); a.set_xticks(S, ["0.5B", "1.5B", "3B", "7B", "14B"], fontsize=7.5); a.minorticks_off(); a.set_ylim(0); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(t, loc="left", fontsize=9.5); a.set_xlim(.42, 30)
    ax[0].set_ylabel("strength (1 = a random order)"); fig.text(.01, .01, "Qwen2.5, state behind the word. Bands: 90 % over draws of the sentences, not over trainings of the model.", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(f"{HERE}/figures/growth.png"); plt.close(fig)


def steering(model):
    R = json.load(open(f"{HERE}/results/steer_{model}.json")); C = [c for c in ("quality", "temperature", "happiness", "weekday", "month") if c in R]; fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True); x = np.arange(len(C)); third, label = ("swap-J++", "J++ swap (told the word)") if "swap-J++" in R[C[0]] else ("lookup", "table of vectors (told the word)")
    for a, (w, t) in zip(ax, (("seen", "Aimed at the word, step seen in training"), ("unseen", "Aimed at the word, step never seen"), ("wide", "Applied to the whole sentence"))):
        for j, (k, col, lab) in enumerate((("mean", BLUE, "steering vector"), ("affine", ORANGE, "affine field"), (third, AQUA, label))):
            if t.endswith("never seen") and k == "lookup": continue
            y = [R[c][k].get(w, R[c][k]["seen"] if w == "unseen" else {})["clean"] for c in C]; b = a.bar(x + (j - 1) * .27, y, .25, color=col, label=lab)
            for p, v in zip(b, y): a.annotate(f"{100 * v:.0f}", (p.get_x() + p.get_width() / 2, max(v, 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=SOFT)
        a.set_xticks(x, C, fontsize=7.5); a.axhline(0, color=BASE, lw=1); a.set_title(t, loc="left", fontsize=9.5); a.set_yticks([0, .5, 1], ["0", "50", "100 %"]); a.set_ylim(-.2, 1.12); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    ax[0].set_ylabel("reached, name and city intact"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=8.5); fig.text(.01, .01, model + ". From nearly straight concepts (left) to rings (right). " + ("The J++ swap never sees a step, so its bar is the same in the first two panels." if third == "swap-J++" else "A table has no entry for a step it was not shown."), fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .04, 1, .94)); fig.savefig(f"{HERE}/figures/steering_{model}.png"); plt.close(fig)


def nano_ring():
    """where the stories went when the emotion ring was walked: the judged mood, one point an angle, 12 stories each"""
    import re
    f = f"{HERE}/results/nano_walk.json"
    if not os.path.exists(f): return
    R = [r for r in json.load(open(f)) if r["judge"]]; pt = lambda k: np.array([[r["judge"]["pleasant"], r["judge"]["energy"]] for r in R if (r["vector"] or "off") == k], float); ang = sorted({int(m[1]) for r in R if r["vector"] and (m := re.match(r"mood(\d+)_", r["vector"]))}); P = {a: pt(f"mood{a}_b26") for a in ang}
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); c = np.array([P[a].mean(0) for a in ang]); z = np.vstack([c, c[:1]]); ax.plot(z[:, 0], z[:, 1], color=BLUE, lw=2, zorder=2); ax.scatter(c[:, 0], c[:, 1], s=60, color=BLUE, edgecolor="white", lw=2, zorder=3)
    o = c.mean(0)
    for a, q in zip(ang, c):
        d = (q - o) / np.linalg.norm(q - o); e = P[a].std(0, ddof=1) / len(P[a]) ** .5; ax.errorbar(*q, xerr=e[0], yerr=e[1], color=BLUE, lw=1, alpha=.45, zorder=1); ax.annotate(f"{a}°" + {0: " pleased", 90: " aroused", 180: " displeased", 270: " drowsy"}.get(a, ""), q, xytext=q + d * (np.array([.95, .42]) if a in (0, 180) else .42), ha="center", va="center", fontsize=9, color="#333333")
    off, rnd = pt("off").mean(0), np.concatenate([pt("random0_b26"), pt("random1_b26")]).mean(0); ax.scatter(*off, marker="s", s=50, color="#555555", zorder=3); ax.annotate("not pushed", off, xytext=(-8, -3), textcoords="offset points", fontsize=9, color="#333333", ha="right"); ax.scatter(*rnd, marker="x", s=45, color="#555555", zorder=3); ax.annotate("random push", rnd, xytext=(4, 9), textcoords="offset points", fontsize=9, color="#333333")
    ax.set_xlabel("judged pleasantness of the story (0 to 9)"); ax.set_ylabel("judged energy (0 to 9)"); ax.set_xlim(.9, 8.7); ax.set_ylim(.6, 6.2); ax.grid(color="#e6e6e6", lw=.7); ax.set_axisbelow(True); [ax.spines[q].set_visible(False) for q in ("top", "right")]
    ax.set_title("Mistral 5 Nano, pushed round its emotion ring", loc="left", fontsize=11); fig.tight_layout(); fig.savefig(f"{HERE}/figures/nano_ring.png", dpi=150); plt.close(fig)


def cost():
    """an edit that is always on: what it reaches against what it costs, without and with the detector"""
    M = [m for m in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-7B-Instruct") if os.path.exists(f"{HERE}/results/quality_{m}.json")]
    if not M: return
    fig, A = plt.subplots(1, len(M), figsize=(5.2 * len(M), 4), sharey=True, squeeze=False)
    for ax, m in zip(A[0], M):
        O = json.load(open(f"{HERE}/results/quality_{m}.json"))
        for k, col, name in (("mean", BLUE, "steering vector"), ("affine", ORANGE, "affine field")):
            for g, face in (("", col), ("+gate", "white")): q = [O[c][k + g] for c in O]; ax.scatter([100 * x["clean"] for x in q], [100 * x["changed"] for x in q], s=60, color=face, edgecolor=col, lw=2, label=name + (", behind a detector" if g else ", always on"), zorder=3, clip_on=False)
            for c in O: ax.annotate(c, (100 * O[c][k]["clean"], 100 * O[c][k]["changed"]), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color="#555555")
        ax.set_title(m, loc="left", fontsize=10); ax.set_xlabel("concept moved, name and city intact (%)"); ax.set_xlim(-3, 108); ax.set_ylim(-1, 50); ax.grid(color="#e6e6e6", lw=.7); ax.set_axisbelow(True); [ax.spines[q].set_visible(False) for q in ("top", "right")]
    A[0][0].set_ylabel("MMLU answers that changed (%)"); fig.legend(*A[0][0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8, frameon=False); fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(f"{HERE}/figures/cost.png", dpi=150); plt.close(fig)


def sizes():
    """bend share of every scale, three sizes of one family and Nano, read under the same conditions"""
    O = json.load(open(f"{HERE}/results/compare.json")); M = [m for m in ("1.5B", "7B", "14B", "Nano 95B") if m in O["quality"]["word"]]; pairs = [("importance", "Importance: straighter in Nano"), ("knowledge", "Knowledge: straighter in Nano"), ("politeness", "Politeness: one list only"), ("certainty", "Certainty: hangs on one word")]
    fig, A = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    for a, (n, t) in zip(A, pairs):
        for name, col, lab in ((n, BLUE, "first words"), (n + " 2", ORANGE, "other words")):
            q = [O[name]["word"][m] for m in M]; y = [x["bend"] for x in q]; e = np.array([[max(x["bend"] - min(x["drop"]), 0), max(max(x["drop"]) - x["bend"], 0)] for x in q]).T; o = -.06 if col == BLUE else .06; a.plot(np.arange(len(M) - 1) + o, y[:-1], color=col, lw=2, zorder=2); a.errorbar(np.arange(len(M)) + o, y, yerr=e, fmt="o", ms=6, mec="white", color=col, elinewidth=1, label=lab, zorder=3)
        a.set_xticks(range(len(M)), [m.replace(" ", "\n") if "Nano" in m else m for m in M], fontsize=8); a.axvline(len(M) - 1.5, color=BASE, lw=1); a.set_ylim(.1, .85); a.set_xlim(-.4, len(M) - .6); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(t, loc="left", fontsize=9.5)
    A[0].set_ylabel("bend / (line + bend)"); A[0].legend(frameon=False, fontsize=8, loc="upper left"); fig.text(.01, .01, "Left of the line: Qwen2.5. 0 = a straight line, above 0.5 = more arc than line. Thin bars: smallest and largest value when one of the words is left out.", fontsize=8, color=SOFT); fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(f"{HERE}/figures/sizes.png"); plt.close(fig)


def leak():
    """how much a protected concept moves, on held-out messages. Layer and strength of every edit were chosen on the validation messages; the grid of validation points is not drawn as a result"""
    f = lambda m: next((p for p in (f"{HERE}/results/surgical_Qwen2.5-{m}-Instruct{t}.json" for t in ("-v2", "")) if os.path.exists(p)), None); M = [m for m in ("1.5B", "7B") if f(m)]; fig, A = plt.subplots(1, len(M), figsize=(4.8 * len(M), 3.4), sharey=True, squeeze=False); K = [("vector", "vector"), ("affine", "affine"), ("split", "separate\nread and write")]
    for a, m in zip(A[0], M):
        R = json.load(open(f(m)))
        for j, (w, col, lab) in enumerate((("clean", BLUE, "clean pairs"), ("messy", ORANGE, "messy pairs"))):
            r = [R[f"{k} / {w}"] for k, _ in K]; b = a.bar(np.arange(3) + (j - .5) * .36, [q["shift"] for q in r], .32, color=col, label=lab); [a.annotate(f"{q['shift']:.2f}\n({q['moved']:.0%})", (v.get_x() + v.get_width() / 2, v.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5, color=SOFT) for q, v in zip(r, b)]
        a.set_xticks(range(3), [t for _, t in K], fontsize=8.5); a.set_title(f"Qwen2.5 {m}", loc="left", fontsize=9.5); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_ylim(0, 2.5)
    A[0][0].set_ylabel("politeness changed by (points of 9)"); A[0][-1].legend(frameon=False, fontsize=8.5, loc="upper right"); fig.text(.01, .01, "Held-out test messages; in brackets how far scared turned to sad. Settings chosen on validation messages. Lower is better.", fontsize=8, color=SOFT); fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(f"{HERE}/figures/leak.png"); plt.close(fig)


def confounds():
    """the bend of every scale before and after the frequency of its words is taken out, the median of the recordings"""
    O = json.load(open(f"{HERE}/results/confounds.json")); M = [m for m in O if m != "angles" and not (m == "Mistral-5-Nano" and "Mistral-5-Nano-mean" in O)]; N = [n for n in O[M[0]] if "bend against frequency" in O[M[0]][n]]; f = lambda n, k: np.median([O[m][n][k]["bend"]["read"] for m in M if n in O[m]]); V = sorted(((f(n, "plain"), f(n, "frequency taken out"), n) for n in N if f(n, "plain") > .3)); fig, a = plt.subplots(figsize=(7.2, .3 * len(V) + 1.3))
    for i, (b, c, n) in enumerate(V): a.plot([b, c], [i, i], color=BASE, lw=2, zorder=1, solid_capstyle="round"); a.scatter(b, i, s=52, color="white", edgecolor=BLUE, lw=2, zorder=3, label="as it is" if not i else None); a.scatter(c, i, s=60, color=BLUE, edgecolor="white", lw=1, zorder=4, label="word frequency taken out" if not i else None)
    a.axvline(0, color=BASE, lw=1); a.set_yticks(range(len(V)), [n for *_, n in V], fontsize=8.5); a.set_xlabel("bend, read without the word itself (1 = exactly where it belongs, 0 = not at all)"); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0); a.legend(frameon=False, fontsize=8.5, loc="upper left"); a.set_title(f"Which bends are only rare words? Median of {len(M)} models, at the word", loc="left", fontsize=10); fig.tight_layout(); fig.savefig(f"{HERE}/figures/confounds.png"); plt.close(fig)


def families():
    """section 2 on other families: the same strengths, one line a family"""
    from .growth import FAMILY
    G = {f: json.load(open(p)) for f in ("qwen", "pythia", "olmo") if os.path.exists(p := f"{HERE}/results/growth{'' if f == 'qwen' else '_' + f}.json")}
    if len(G) < 2: return
    look = {"qwen": (BLUE, "o", "Qwen2.5"), "pythia": (ORANGE, "s", "Pythia"), "olmo": (AQUA, "D", "OLMo 2")}; fig, ax = plt.subplots(1, 4, figsize=(12, 3.3), sharex=True)
    for a, (n, k, t) in zip(ax, (("number", "bend", "Numbers: bend"), ("age", "bend", "Ages: bend"), ("temperature", "line", "Temperature: line"), ("quality", "line", "Quality: line"))):
        for f, O in G.items():
            col, mark, name = look[f]; q = O[n][k]["sizes"]; x = [FAMILY[f][s][0] for s in q]; v = list(q.values()); a.fill_between(x, [r["lo"] for r in v], [r["hi"] for r in v], color=col, alpha=.15, lw=0); a.plot(x, [r["mid"] for r in v], color=col, lw=2, marker=mark, ms=5.5, mec="white", label=name)
        a.axhline(1, color=BASE, lw=1); a.set_xscale("log"); a.set_xticks([.16, .5, 1.5, 7, 15], ["160M", "0.5B", "1.5B", "7B", "15B"], fontsize=7.5); a.minorticks_off(); a.set_ylim(0); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(t, loc="left", fontsize=9.5)
    ax[0].set_ylabel("strength (1 = a random order)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=8.5); fig.text(.01, .01, "State behind the word. Bands: 90 % over draws of the sentences, not over trainings. Pythia: the same training text for every size.", fontsize=8, color=SOFT); fig.tight_layout(rect=(0, .05, 1, .93)); fig.savefig(f"{HERE}/figures/families.png"); plt.close(fig)


def names():
    """edits from names alone: how deep in the model a word can still be swapped. 300 ordinary words at once, and the concepts"""
    M = [(m, t) for m, t in (("Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B"), ("Qwen2.5-7B-Instruct", "Qwen2.5 7B"), ("Mistral-5-Nano", "Mistral 5 Nano 95B")) if os.path.exists(f"{HERE}/results/names_{m}.json") and os.path.exists(f"{HERE}/results/swaps_{m}.json")]
    if not M: return
    deep = {"Qwen2.5-1.5B-Instruct": 28, "Qwen2.5-7B-Instruct": 28, "Mistral-5-Nano": 40}; fig, A = plt.subplots(1, len(M), figsize=(4.1 * len(M), 3.6), sharey=True, squeeze=False)
    for a, (m, t) in zip(A[0], M):
        N = json.load(open(f"{HERE}/results/names_{m}.json")); W = json.load(open(f"{HERE}/results/swaps_{m}.json"))["by_layer"]; L = sorted(map(int, W)); x = [100 * l / deep[m] for l in L]; f = lambda C: [100 * np.mean([N[c]["by_layer"][str(l)]["clean"] for c in C if c in N]) for l in L]
        for y, col, mark, lab in ((f(("month", "weekday")), BLUE, "o", "months, weekdays"), (f(("quality", "temperature", "happiness")), ORANGE, "s", "scales, mean of 3"), ([100 * W[str(l)]["clean"] for l in L], AQUA, "D", "300 random words at once")): a.plot(x, y, color=col, marker=mark, ms=6.5, mec="white", lw=2, label=lab, clip_on=False, zorder=3)
        a.set_title(t, loc="left", fontsize=9.5); a.set_ylim(0, 104); a.set_xlim(0, 65); a.set_yticks([0, 50, 100], ["0", "50", "100 %"]); a.set_xlabel("depth of the edit, % of the blocks"); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    A[0][0].set_ylabel("reached, name and city intact"); fig.legend(*A[0][0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=8.5); fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(f"{HERE}/figures/names.png"); plt.close(fig)


def idea():
    """left: on which sentences a detector opens; right: how far the edit behind it moves them"""
    M = [(m, t) for m, t in (("Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B"), ("Qwen2.5-7B-Instruct", "Qwen2.5 7B"), ("Mistral-5-Nano", "Mistral 5 Nano 95B")) if os.path.exists(f"{HERE}/results/idea_{m}.json")]; R = [(t, [v for v in json.load(open(f"{HERE}/results/idea_{m}.json")).values() if "foreign" in v]) for m, t in M]; R = [(t, O) for t, O in R if O]
    if not R: return
    kinds = [("real", "says the word"), ("synonym", "another word for it"), ("idea", "only shows it"), ("other", "the word, other sense"), ("neutral", "says nothing"), ("foreign", "says nothing of it,\nbut something else")]; fig, A = plt.subplots(1, len(R), figsize=(1.2 + 3.7 * len(R), 3.5), sharey=True, squeeze=False); y = np.arange(len(kinds))[::-1]
    for a, (t, O) in zip(A[0], R):
        for d, col, mark, lab in (("words", ORANGE, "s", "taught with the words"), ("all", BLUE, "o", "taught with ideas and counterexamples")):
            V = np.array([[v["foreign"][d]["foreign"] if k == "foreign" else v["detect"][d]["open"][k] for k, _ in kinds] for v in O]) * 100; off = .14 if d == "words" else -.14; a.hlines(y + off, V.min(0), V.max(0), color=col, lw=2, alpha=.35); a.scatter(V.mean(0), y + off, s=52, color=col, marker=mark, edgecolor="white", lw=1, zorder=3, label=lab, clip_on=False)
        a.axhline(2.5, color=BASE, lw=1); a.set_xlim(-2, 102); a.set_xticks([0, 50, 100], ["0", "50", "100 %"]); a.set_yticks(y, [n for _, n in kinds], fontsize=8.5); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); a.set_title(f"{t}, {len(O)} concepts", loc="left", fontsize=9.5); a.set_xlabel("sentences on which it opens")
    A[0][0].annotate("should open", (.2, 2.62), xycoords=("axes fraction", "data"), ha="left", fontsize=7.5, color=SOFT); A[0][0].annotate("should stay shut", (.2, 2.22), xycoords=("axes fraction", "data"), ha="left", fontsize=7.5, color=SOFT); fig.legend(*A[0][0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=8.5); fig.text(.01, .01, "Mark: mean of the concepts. Bar: lowest to highest.", fontsize=8, color=SOFT); fig.tight_layout(rect=(0, .04, 1, .92)); fig.savefig(f"{HERE}/figures/idea.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(HERE + "/figures", exist_ok=True); shapes(); growth(); [steering(f[6:-5]) for f in sorted(os.listdir(HERE + "/results")) if f.startswith("steer_")]
    nano_ring(); cost(); sizes(); leak(); confounds(); families(); names(); idea()
