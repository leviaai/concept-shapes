"""What holds for the single story? Split halves of the texts of each story: how much of the spread between stories is the draw, which stories respond, and what in the unedited texts foretells it.
    python -m phase3.night.single MODEL NAME [arm ...]"""
import json, sys
import numpy as np
from scipy.stats import spearmanr
from shapes.record import HERE
from phase2.emotion import short


def main(model, name, *arms):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; Z = np.load(D + "_read.npz"); R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; f = {c: Z[c][:, :, 0] for c in Z.files}; n = f["none|"]; S = n.shape[1]; h = [np.arange(S) % 2 == j for j in (0, 1)]; O = {}; m = lambda x: np.nanmean(x, 1); sd = np.nanstd(n, 1); z = m(n); arms = arms or [c[:-2] for c in f if c.endswith("|+")]
    print("no edit: spread inside a story", round(float(np.nanmean(sd)), 2), "| stories whose texts hardly vary (sd < .3):", round(float((sd < .3).mean()), 2))
    for a in arms:
        u, d = f[f"{a}|+"], f[f"{a}|-"]; s = m(u) - m(d); g = np.random.default_rng(0); rel = []
        for _ in range(50): p = g.permutation(S); i, j = p[:S // 2], p[S // 2:]; x, y = m(u[:, i]) - m(d[:, i]), m(u[:, j]) - m(d[:, j]); ok = ~np.isnan(x + y); rel.append(np.corrcoef(x[ok], y[ok])[0, 1])
        r = float(np.mean(rel)); r = 2 * r / (1 + r); ok = ~np.isnan(s + z); v = float(np.nanvar(s)); up, down = m(u) - z, z - m(d); room = np.minimum(z, 9 - z); one = u[:, 0] - d[:, 0]
        O[a] = dict(mean=round(float(np.nanmean(s)), 2), sd_between_stories=round(v ** .5, 2), reliability=round(r, 2), sd_without_the_draw=round(max(v * r, 0) ** .5, 2), one_text=dict(right=round(float(np.nanmean(one > .25)), 2), wrong=round(float(np.nanmean(one < -.25)), 2)), all_texts=dict(right=round(float(np.mean(s[ok] > .25)), 2), wrong=round(float(np.mean(s[ok] < -.25)), 2), both_ways=round(float(np.mean((up > .25)[ok] & (down > .25)[ok])), 2)), spearman_with_spread=round(float(spearmanr(s[ok], sd[ok])[0]), 2), spearman_with_room=round(float(spearmanr(s[ok], room[ok])[0]), 2), up_with_level=round(float(spearmanr(up[ok], z[ok])[0]), 2), down_with_level=round(float(spearmanr(down[ok], z[ok])[0]), 2)); print(f"{a:28s}", O[a], flush=True)
    json.dump(O, open(D + "_single.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
