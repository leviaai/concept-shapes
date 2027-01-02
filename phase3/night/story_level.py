"""Single stories: of the stories of a run, how many did an edit move the right way, by how much, and how many the open motive? Every story has k texts, so the count is corrected for the noise of k texts by splitting them in halves.
    python -m phase3.night.story_level MODEL NAME [ARM;ARM]   -> results/.../NAME_stories.json"""
import json, sys
import numpy as np
from shapes.record import HERE
from phase2.emotion import short


def main(model, name, arms=""):
    G = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_read.npz"); z = G["none|"][:, :, 0]; O = {}; ok = lambda v: v[~np.isnan(v)]
    for a in (arms.split(";") if arms else dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+"))):
        u, d = (G[f"{a}|{s}"][:, :, 0] for s in "+-"); w = np.nanmean(u, 1) - np.nanmean(d, 1); h = u.shape[1] // 2; h1, h2 = (np.nanmean(u[:, q], 1) - np.nanmean(d[:, q], 1) for q in (slice(0, h), slice(h, None))); m = ~np.isnan(h1 + h2); rel = np.corrcoef(h1[m], h2[m])[0, 1]; w = ok(w); pairs = (u[:, :, None] > d[:, None, :]) + .5 * (u[:, :, None] == d[:, None, :]); pairs = np.where(np.isnan(u[:, :, None] + d[:, None, :]), np.nan, pairs)
        O[a] = dict(mean=round(float(w.mean()), 2), right_way=round(float((w > 0).mean()), 2), by_half_a_point=round(float((w > .5).mean()), 2), by_one=round(float((w > 1).mean()), 2), wrong_way_by_half=round(float((w < -.5).mean()), 2), quarters=np.quantile(w, [.1, .25, .5, .75, .9]).round(2).tolist(), one_text_up_above_one_text_down=round(float(np.nanmean(pairs)), 3), halves_agree=round(float(rel), 2)); print(f"{a:36s}", O[a], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{name}_stories.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
