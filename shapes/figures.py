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
    R = json.load(open(f"{HERE}/results/steer_{model}.json")); C = [c for c in ("quality", "temperature", "happiness", "weekday", "month") if c in R]; fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True); x = np.arange(len(C))
    for a, (w, t) in zip(ax, (("seen", "Aimed at the word, step seen in training"), ("unseen", "Aimed at the word, step never seen"), ("wide", "Applied to the whole sentence"))):
        for j, (k, col, lab) in enumerate((("mean", BLUE, "steering vector"), ("affine", ORANGE, "affine field"), ("swap-J++", AQUA, "J++ swap (told the word)"))):
            y = [R[c][k].get(w, R[c][k]["seen"] if w == "unseen" else {})["clean"] for c in C]; b = a.bar(x + (j - 1) * .27, y, .25, color=col, label=lab)
            for p, v in zip(b, y): a.annotate(f"{100 * v:.0f}", (p.get_x() + p.get_width() / 2, max(v, 0)), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=SOFT)
        a.set_xticks(x, C, fontsize=7.5); a.axhline(0, color=BASE, lw=1); a.set_title(t, loc="left", fontsize=9.5); a.set_yticks([0, .5, 1], ["0", "50", "100 %"]); a.set_ylim(-.2, 1.12); a.grid(axis="y", color=GRID, lw=.6); a.set_axisbelow(True)
    ax[0].set_ylabel("reached, name and city intact"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=8.5); fig.text(.01, .01, model + ". From nearly straight concepts (left) to rings (right). The J++ swap never sees a step, so its bar is the same in the first two panels.", fontsize=8, color=SOFT)
    fig.tight_layout(rect=(0, .04, 1, .94)); fig.savefig(f"{HERE}/figures/steering_{model}.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(HERE + "/figures", exist_ok=True); shapes(); growth(); [steering(f[6:-5]) for f in sorted(os.listdir(HERE + "/results")) if f.startswith("steer_")]
