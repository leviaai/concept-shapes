"""Spread and levels of a judged run, one line an arm."""
import sys
import numpy as np
from shapes.record import HERE
Z = np.load(f"{HERE}/results/phase3/{sys.argv[1].split('/')[-1]}/night/{sys.argv[2]}_read.npz")
for c in Z.files: x = Z[c]; print(f"{c:30s}", x.shape, "mean", np.round(np.nanmean(x, (0, 1)), 2), "spread inside a story", np.round(np.sqrt(np.nanmean(np.nanvar(x, 1, ddof=1), 0)), 2), "nothing said", np.round(np.isnan(x).mean((0, 1)), 3))
