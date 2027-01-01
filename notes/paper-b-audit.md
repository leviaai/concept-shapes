# Paper B: what was checked in the older code

Reviewed revision `b556d65`; work started at `bfc3182`, which is the same code (one README commit later), so nothing on the list was solved already.

| Where | Point | State |
|---|---|---|
| `shapes/surgical.py` `split` | divided by the variance of each label alone; with correlated labels every reading mixes the traits, and `R'W = I` does not show it | **corrected** (`conditional_axes`); old formula kept as `norm="marginal"`; tests in `tests/test_axes.py` with cosine .6 and correlation .8, unequal variances, four protected traits, nearly equal labels, one-hot blocks |
| `surgical.py` `write` | learned the tone from crossed messages while the edits beside it learned from clean or messy pairs | **corrected**: same pairs for all; the privileged version runs as `write crossed` |
| `surgical.py`, `figures.py` | `leak.png` drew the best of the validation grid | **corrected**: held-out messages, settings chosen on validation |
| `shapes/protect.py` | a target was left out when its gap was small on the TEST letters | **corrected**: decided on validation letters; weak targets are run and marked |
| `shapes/idea.py` | "a concept it never met" kept the layer and penalty that were chosen with it | **corrected**: `never_met`; old and strict numbers side by side in `results/behave/*/audit.json` |
| `shapes/idea_many.py` | the same: layer and penalty come from `idea.py` | **open**: its curve (how many counterexamples are needed) is not rerun |
| `shapes/idea_long.py` | threshold set on whole sentences, used on sentences that are only beginning | **confirmed** (figure `behave_gate`); new gate with thresholds by length |
| `shapes/idea_long.py`, `idea_free.py` | single ratings were not saved | **corrected** for everything new (`results/behave/*/*.jsonl`); the old runs cannot be recomputed from single ratings |
| `shapes/idea_free.py` | name check by substring | **open**: the new benchmark asks a judge for kept, contradicted and invented facts instead |
| `shapes/senses.py`, `quality.py` | the detector's threshold sees ordinary words of the very prompts it is tested in (`rest`) | **open**: confirmed by reading, not rerun; these numbers are somewhat too kind. The new detector has nothing of its test texts |
| `shapes/gain.py` | edits compared at their own best layers | **open** |
| `shapes/survey.py`, `geometry.py`, `confounds.py` | p values of many concepts without a correction; orders shuffled anew for every component | **already corrected in part**: since `f004fca` every saved readout carries a q value (false discovery rate over all concepts of a model and position), and the survey prints `+` only for q < .05. Of 780 readouts in the eight saved surveys, 84 have p < .05 but q >= .05: these should not be read as findings. The separate shuffles per component are still so |
| `shapes/bake.py` | baked neurons were plain attributes, not buffers, so saving the model lost them | **corrected**: they are buffers now, with a test that saves and loads them; no saved result depended on it |
| `tests/test_shapes.py` | three tests returned silently without a card | **corrected**: they say that they are skipped |
