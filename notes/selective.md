# Selective steering: what survives mathematics, made-up data and Qwen 1.5B

Started 2027-01-01 16:45 UTC from `c45ae2e`, after a research text (`Selective-steering.md`, kept outside this repo) written for `67f59c3`. What its runner uses (`shapes/`, `behave/write.py`, `behave/control.py`, the final logs) has not changed since. Its runner is `selective/runner.py`, as supplied. Only 1.5B is used here; no Nano, no prompting studies; the benchmark's final split is not touched.

## 1. Mathematics (`selective/maths.py`, `tests/test_selective.py`)

All formulas of the text hold: blind detector = constrained optimum, invariance to its writer, address and residual, graded transport, commitment numbers, tilt, cancellation, repair, isometry, least KL with facts kept, 29 of 29. Three things follow that the text does not say, or only in passing:

- **Blind to the writer is not blind to the value.** The identity covers what this writer can add. The same value put in other words can move the state in other directions.
- **"One further" on an even ring is a reflection.** Twelve months: determinant -1 on the contrasts. `shapes/fields.py` forces a rotation, so its month map cannot be exact; seven days can.
- **Any table of pairs fits** once the edit has as many dimensions as values less one. Landing on the right value does not show a rule.

## 2. Made-up states (`selective/synthetic.py`, results/selective/synthetic.json)

See section 4 for the numbers.

## 3. Predictions for 1.5B, written before the runs

Seen before writing: the supplied runner at layer 7 (48 cases): with months and roles reversed the ordinary gate picks the right slot in 0 %, the blind one in 9 %, the known place gives 45 of 48.

| | Question | Script | Prediction |
|---|---|---|---|
| S1 | Why does the blind gate fail, and what repairs it? | `selective/who.py` | The month can still be read after the writer's directions are taken out (over 80 %). Blind to the value over several wordings helps but stays below 80 %; 2 to 4 counterexamples among 32 pairs bring the ordinary gate above 95 %. So the constraint is not needed where a few counterexamples can be had |
| S2 | Can a gate tell whose value it is, when the REQUEST names the person and the names are new? | `selective/who.py` | Not at the early layers where the word can be edited (below 70 % at layers 3 to 7), yes in the middle (over 90 % at 14 to 20). A clean first pass that reads late and a second that writes early then solves both, and the gate never sees an edited state |
| S3 | Does a map that may reflect, or the address map, mend the months? | `selective/move.py` | Months after three steps from .94 to 1.0 on 1.5B; nothing changes for weekdays and scales |
| S4 | Is there a rule, or a table? Steps from and to a value left out of the fitting | `selective/move.py` | Scales: the address map, placing the missing value between its neighbours, keeps half or more of the effect; the affine map loses more. So a scale is a line with places on it, not a table |
| S5 | Do the edits move an idea that is only implied? | `selective/implied.py` | Single steps learned on named words do nothing useful (under .2 of the asked-for distance). A direction from implied sentences moves the answer, about .5, and the writing less, about .3; placing by a reader is no better than one fixed strength, because the reader is off by about 2 points |
| S6 | What is left of a push when it stops and the history is rebuilt clean? | `selective/last.py` | Most of the effect on the later text is carried by the words already written, not by the altered memory: clean replay keeps over two thirds. Short prefixes (8 tokens) keep little |

## 4. Made-up states: numbers

| reversed pairs, share right | ordinary | blind to the writer | blind to the value |
|---|---|---|---|
| leak 0, crossed 0 | 0.95 | 1.00 | 1.00 |
| leak 0, crossed 2 | 1.00 | 1.00 | 1.00 |
| leak 0.3, crossed 0 | 0.90 | 1.00 | 1.00 |
| leak 0.3, crossed 2 | 1.00 | 1.00 | 1.00 |
| leak 1.0, crossed 0 | 0.01 | 0.97 | 1.00 |
| leak 1.0, crossed 2 | 1.00 | 1.00 | 1.00 |

leak: how much of the value shows outside the directions of the writer (1 = as much as inside); crossed: counterexamples among 32 training pairs.

- **Ring of twelve**, steps of one run once, twice, three times: the map forced to be a rotation lands right in .96, .82, .67, the address map in 1.0 every time. Ring of seven: both 1.0.
- **A dial that reads the start cannot be more precise than its reader**: it passes on `share of the gap closed` times the reader's error, whatever the writer does (reader off by s = 1, that is .8 on average, 70 % of the gap closed: .56).
- **Best of four by four futures each** promises .72 and gives .55 (plain .40, a perfect choice .62): a choice has to be verified on new draws.
- **Commitment from 30 beginnings with 4 futures each** has a spread of .07 around .625: enough for a coarse screen.

## 5. Qwen 1.5B

**S1. The blind gate works late in the model and not where words are edited.** Reversed tie, another wording, mean of ten draws of the month halves (chance .50):

| layer | month still read without the writer's 12 directions | ordinary, no counterexample | blind to the writer | blind to the value | ordinary, 4 counterexamples in 32 |
|---|---|---|---|---|---|
| 3 | 0.38 | 0.00 | 0.56 | 0.65 | 0.48 |
| 7 | 0.18 | 0.00 | 0.61 | 0.65 | 0.50 |
| 11 | 0.29 | 0.00 | 0.52 | 0.70 | 0.53 |
| 15 | 0.59 | 0.00 | 0.77 | 0.76 | 0.75 |
| 19 | 0.80 | 0.00 | 0.99 | 1.00 | 0.98 |
| 23 | 0.68 | 0.00 | 0.96 | 1.00 | 0.92 |

At layers 3 to 11 no gate gets past .74, not even with half of the pairs crossed (.57 to .66 for the ordinary one): which slot a month stands in is hardly written into its state yet. The supplied pilot (layer 7) fails for that reason, and because part of the month survives outside the writer's directions. At layer 19 the constraint does all that is claimed (.00 to .99). Predicted: month readable over 80 % without the writer's directions (wrong, .18 to .80); blind to the value below 80 % (right early, wrong late); counterexamples bring the ordinary gate above 95 % (only from layer 19).

**S2. Read late in a clean pass, write early in a second one.** The request names the person; two people follow; new names, new wording. One month further for the named person alone (400 prompts, those answered rightly before: 386):

| gate | target moved and the other kept | the other changed | named person absent: nothing touched |
|---|---|---|---|
| everyone | 0.00 | 1.00 | 0.00 |
| one pass, gate at the edit | 0.40 | 0.60 | 0.01 |
| two passes, late gate | 0.98 | 0.02 | 1.00 |
| told the right place | 0.98 | 0.02 | 1.00 |

The late gate reads layer 19, value (the best of 26 places on 600 other sentences with the same new names and wording, so a little too good). It was taught on months and moods together; taught on months alone it still picks the right person's mood at the full stop of layers 9, 11, 17 and 19 (.97 to 1.00 both right). The gate never sees an edited state, so the invariance asked for holds without any constraint. Cost: a second pass over the prompt. Predicted, and right.

**S3. Months mended.** Single steps, +1 +2 +3 -3, test sentences:

| | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| forced to be a rotation (before) | 1.00 0.99 0.94 1.00 | 1.00 1.00 1.00 1.00 | 0.53 0.67 0.63 0.83 | 0.88 0.92 0.96 0.94 | 0.92 0.97 0.98 0.97 |
| may reflect | 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 | 0.53 0.69 0.55 0.77 | 0.88 0.92 0.95 0.94 | 0.92 0.97 0.98 0.97 |
| address map | 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 | 0.49 0.70 0.63 0.76 | 0.87 0.89 0.94 0.95 | 0.88 0.92 0.98 0.97 |
| address map, noise weighed | 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 | 0.51 0.67 0.62 0.81 | 0.87 0.90 0.94 0.95 | 0.90 0.94 0.98 0.97 |

**S4. A table for rings, a line for two of three scales.** One value left out of everything that is fitted; steps from it / to it (the same steps with nothing left out):

| | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| forced to be a rotation (before) | 0.04 / 0.08 (0.97) | 0.00 / 0.00 (1.00) | 0.11 / -1.28 (0.63) | -0.09 / -0.44 (0.95) | 0.41 / 0.10 (0.97) |
| may reflect | 0.00 / 0.02 (1.00) | 0.01 / 0.00 (1.00) | 0.14 / -1.28 (0.59) | -0.15 / -0.23 (0.95) | 0.35 / -0.25 (0.97) |
| address map | 0.24 / 0.00 (1.00) | 0.06 / 0.00 (1.00) | -0.07 / 0.28 (0.61) | 0.26 / 0.67 (0.93) | 0.69 / 0.80 (0.96) |
| address map, noise weighed | 0.28 / 0.00 (1.00) | 0.20 / 0.00 (1.00) | -0.11 / 0.29 (0.59) | 0.36 / 0.67 (0.93) | 0.72 / 0.82 (0.96) |

So "one month further" is twelve learned pairs and no rule. On quality and, less, on temperature the address map reaches a value it has never seen by its place between the neighbours; the affine maps do not. Predicted half or more for all scales: right for quality, half right for temperature, wrong for happiness.
