# From what a state says to what an edit does

Started 2027-01-01 12:40 UTC, beside the Paper B benchmark. Nothing here uses the benchmark's final split, and no result of the benchmark's final run was known when the predictions below were written.
Status of each part: **planned** (no code), **written** (code and CPU tests, not run), **run**.

## Checked before any experiment (derivations and code reading, not results)

- `lens.swap` by a part a is the mirror h - 2 a d (d'h), d the unit contrast of the two lens directions. a = 1 is the exact swap. The strengths tried so far (2, 4, 8, 16) all go beyond it. True, and tested in `tests/test_causal.py`.
- That does not yet say that smaller strengths are better. The old runs mostly chose 8 or 16, the top of the grid.
- `fields.py` holds the affine edit at t = 1 only. The paper (arXiv 2612.33654, appendix C) defines every t through the matrix logarithm, with a smaller rotation where no real logarithm exists. `causal/maths.py` now has both.

## Experiments and predictions

| | Question | Code | Status | Prediction |
|---|---|---|---|---|
| E1 | Does J++ do better at or below the exact swap, centred, or set to the value's place? | `causal/swaps.py` | written | Parts up to 1 at one layer do little (clean < .2 on most concepts); "set" beats "exchange" on scales; a band of layers needs smaller parts |
| E2 | Does a fitted affine step land on the values between its ends? | `causal/halfway.py` | written | Flow beats the scaled step on rings (months, weekdays) and ties on scales; maps fitted on steps of one value beat both |
| E4 | How much control of one trait is left when four others must not move? | `causal/levers.py` | written | 7B keeps a larger part than 1.5B; at full size the mixture leaks less than the plain vector on 7B, and its advantage shrinks from the first-order forecast |
| E5 | Does the Fisher metric choose better mixtures than plain length? | same | written | Lower KL at the same movement, little change in leak |
| E6 | Phrase gradients, effects by distance, clusters weighted by what they do | same | written | "ask" is the most efficient to first order but transfers worst to full size; "say" beats the single-word J++ contrast on tone and style |
| E3 | Evidence apart from judgement: can the verdict move while the facts and the sensitivity to them stay? | `causal/verdict.py` | written | The benchmark's quality vector moves both answers. The split verdict direction moves the other answer less than half as much on 7B, and the ear for facts stays above .8. As a writer it is no better than the dial |
| E7 | Does a forecast of the final degree, given the push, beat a reading of the present one? | `causal/forecast.py`, method `forecast` in `options.py` | written | After 4 to 8 tokens state + push beats state alone by .1 to .3 points; the product adds nothing measurable. The planner ties with the open-loop controller |
| E8 | How often does plain sampling already reach the target (best of N)? | `best of 16` in `options.py` | written | Targets on the source's own side only. The reader's pick beats every edit in damage and loses in error at the far targets |
| E9 | How far are the edits from the least KL that could do the same? | `causal/cost.py` | written | Ten times or more above the bound everywhere |
| E10 | Can steering be written into the weights? By hindsight: every rated answer is an example of the degree it got | `causal/distil.py` (1.5B) | written | Smaller error than the same request before training and than the 1.5B controller, at less damage; KL on ordinary text below .02 |
| N1 | Can the safe strength be forecast from the KL it causes, without writing a text? | `causal/cost.py` | written | Within a factor 1.5 for half of the limits, better than one strength for all; the KL at full size better than the curvature at zero |
| N2 | Is a push spread over layers gentler than one push at equal effect? | part of `swaps.py` (band) | written | see E1 |
| N3 | Is a contrast of prompts at the output (logits + w (l+ - l-)) a stronger baseline than any edit of states? Is simply asking, with calibrated numbers? | `contrast`, `asked, calibrated` in `options.py` | written | Yes: both reach the far targets on 7B that no edit reaches, with a smaller error than the frozen controllers |

The second half of the predictions (E3, E7 to E10, N1, N3) was added at 12:44 UTC, before any of these parts was run.

## Rules

Layers, strengths and ranks are chosen on validation items, numbers come from test items of the older benches (`shapes/steer.py`, `shapes/protect.py`). `options.py`, `forecast.py`, `cost.py` and `distil.py` use the benchmark's fit, calibration and development sources, never the final ones. Those benches were inspected before, so everything here is exploratory. A first-order number (gradient, Fisher) is a forecast, never a result: only the edits run at full size count.
