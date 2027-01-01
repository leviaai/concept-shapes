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

Added after S1 to S6 had been read (17:05 UTC), before S7 ran:

| | Question | Script | Prediction |
|---|---|---|---|
| S7 | Do the late gate and the step edit change one person's mood in a story that the model writes again, and leave the other person and the facts alone? | `selective/story.py` | The gate, taught on single sentences, is right for both people in 90 % of the stories. Two passes reach .7 of the way for the target and move the other person by under half a point; a vector everywhere reaches about .5 and moves the other person by more than a point |
| S8 | Can the model still think while it is edited? (asked by the user after S5 to S7) | `selective/ability.py` | Always on, the vectors change 10 to 30 % of 400 exam answers and cost a few points, the single steps more. Two passes open in under 2 % of the exam questions and change under 1 % of the answers. In the sums they find the right word by themselves in 90 %, and the sums stay as right as before (within 3 points) |
| S9 | The gate missed the named person in 100 % of the sums when he or she came second. Do lessons with other sentences between the two people repair that, in layouts never seen? | `selective/layouts.py` | Yes at layers 15 to 19: 90 % both right in the sums and in `diary`, less with three people (70 %) |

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

**S5. Ideas that no word names.** Asked for: three points more / less than the model's own rating. Left its own answers (score 1 = exact, name and city still known), then OLMo's reading of what it writes (points moved in the asked-for direction / change in facts kept, sentence said again).

| answers, up / down | happiness | temperature | quality |
|---|---|---|---|
| named steps | 0.43 (1.00) / 0.56 (0.14) | 0.57 (0.68) / 0.58 (0.97) | 0.69 (0.57) / 0.59 (0.00) |
| named vector | 0.44 (0.96) / 0.48 (0.99) | 0.70 (0.99) / 0.64 (0.99) | 0.45 (0.89) / 0.58 (0.89) |
| implied vector | 0.55 (1.00) / 0.49 (0.99) | 0.69 (0.97) / 0.62 (0.99) | 0.51 (0.98) / 0.54 (0.93) |
| implied, placed | 0.29 (0.99) / 0.57 (0.92) | 0.68 (0.81) / 0.56 (0.91) | 0.44 (0.98) / 0.35 (0.82) |
| random | 0.21 (0.99) / 0.08 (0.96) | -0.02 (0.95) / 0.00 (1.00) | 0.24 (0.98) / 0.01 (0.99) |

| written, up / down | happiness | temperature | quality | next two sentences, mean of all six |
|---|---|---|---|---|
| named steps | +0.3 (+0.1) / +4.2 (-4.5) | +1.8 (-3.1) / +0.1 (-0.4) | +1.9 (-1.8) / +1.6 (-2.5) | +1.02 |
| named vector | +1.4 (-1.6) / +0.8 (-0.4) | +1.3 (-2.4) / +0.6 (-1.6) | +0.4 (-0.7) / +1.5 (-2.3) | +0.70 |
| implied vector | +0.5 (-0.7) / +0.7 (-0.9) | +1.8 (-2.9) / +0.7 (-2.0) | +0.9 (-0.8) / +1.1 (-1.0) | +0.68 |
| implied, placed | +1.1 (-1.0) / +1.2 (-2.7) | +1.8 (-3.1) / +0.8 (-2.5) | +0.2 (-0.5) / +1.2 (-1.8) | +0.84 |
| random | +0.1 (+0.0) / +0.2 (-0.1) | +0.2 (-0.1) / -0.2 (-0.1) | -0.0 (-0.1) / -0.1 (+0.1) | +0.07 |

Directions learned on named words do carry over to sentences without such a word; predicted under .2, found .43 to .69 in the answers, as good as directions learned on implied sentences. But nothing here is a dial. In the writing about a third of the asked-for three points arrives, and almost every edit that moves the text loses facts (0.4 to 4.5 points of 9); the single steps are the worst of them (the largest shifts are wrecked sentences: name and city known in 0 to 14 %). Reading the start first does not help: the reader is off by 1.2 to 2.4 points, and a dial passes that on (section 4). One reason is not a matter of method: in these sentences the facts ARE the mood ("folded each page and left them in an empty mailbox"), so a brighter sentence has to have other facts.

**S6. A push leaves nothing behind.** The benchmark's push, 4 units, always on, for the first tokens; then it stops. Effect on the text written AFTER that, points of 9 in the pushed direction:

| | still pushed | pushed words, altered memory | pushed words, rebuilt clean | plain words, altered memory |
|---|---|---|---|---|
| happiness, 8 tokens | +1.14 [+0.98, +1.28] | -0.05 [-0.13, +0.02] | -0.07 [-0.14, -0.00] | +0.02 [-0.04, +0.08] |
| happiness, 24 tokens | +1.08 [+0.96, +1.19] | -0.01 [-0.10, +0.08] | -0.02 [-0.10, +0.05] | +0.06 [+0.02, +0.11] |
| temperature, 8 tokens | +0.39 [+0.31, +0.48] | +0.07 [+0.00, +0.14] | +0.03 [-0.03, +0.09] | +0.04 [-0.02, +0.10] |
| temperature, 24 tokens | +0.40 [+0.30, +0.50] | +0.14 [+0.08, +0.21] | -0.01 [-0.08, +0.07] | +0.14 [+0.07, +0.21] |

Later cuts, texts of up to 140 tokens, and how far the push had moved the beginning itself:

| | the beginning | still pushed | pushed words, altered memory | pushed words, rebuilt clean | sources |
|---|---|---|---|---|---|
| happiness, 48 tokens | +0.98 [+0.77, +1.20] | +1.49 [+1.20, +1.78] | +0.07 [-0.16, +0.29] | +0.22 [+0.02, +0.40] | 30 |
| happiness, 72 tokens | +1.17 [+0.77, +1.64] | +0.80 [+0.53, +1.09] | +0.09 [-0.23, +0.40] | -0.03 [-0.40, +0.28] | 9 |
| temperature, 48 tokens | +0.31 [+0.21, +0.41] | +0.38 [+0.29, +0.48] | +0.16 [+0.09, +0.25] | +0.00 [-0.08, +0.08] | 50 |
| temperature, 72 tokens | +0.34 [+0.24, +0.45] | +0.27 [+0.15, +0.38] | +0.09 [-0.02, +0.21] | +0.02 [-0.07, +0.11] | 48 |

So the words that are already written do carry the push, and the words after it do not. These are retellings: the source stands in the prompt and pulls the text back. In free stories this is not measured. Happiness at 72 tokens rests on 9 sources.

Natural texts, no push: share of the spread in the finished text's degree (within a source) that the first tokens have already fixed: happiness 0.10 [-0.05, 0.29] after 8, 0.18 [0.05, 0.40] after 24, 0.24 [-0.07, 0.72] after 48; temperature 0.11 [-0.04, 0.29] after 8, 0.37 [0.14, 0.54] after 24, 0.60 [0.44, 0.72] after 48. Half precision makes a rebuilt memory differ a little from the running one (another token in 1.1 to 1.4 % of the choices; 0 in full precision); all four cells are rebuilt, so it blurs them alike.

**S7. One person's mood in a story that the model writes again.** 128 stories with two people, 24 whose request names somebody else. Three values up or down. way: how much of the way to the text about the changed word (0 = nothing done); the other: signed shift in the same direction; points of 9:

| | way [95 %] | named person moved | the other moved along | absent: change | facts |
|---|---|---|---|---|---|
| everywhere | 0.06 [-0.04, +0.15] | +0.16 | +0.33 [+0.19, +0.48] | 0.60 | 0.26 |
| one pass | 0.39 [+0.26, +0.49] | +0.71 | +0.20 [+0.02, +0.37] | 0.80 | 0.24 |
| two passes | 0.41 [+0.30, +0.50] | +0.69 | +0.02 [-0.06, +0.11] | 0.00 | 0.23 |
| two passes, stories | 0.65 [+0.55, +0.73] | +1.03 | -0.02 [-0.11, +0.08] | 0.00 | 0.24 |
| told | 0.65 [+0.55, +0.73] | +1.03 | -0.02 [-0.12, +0.08] | 0.00 | 0.24 |
| word changed | 1.00 [+1.00, +1.00] | +0.98 | -0.13 [-0.25, -0.01] | 0.00 | 0.25 |

`two passes, stories`: the gate also saw the three other stories, with other names; it is then right for both people in all 128 and never opens for the absent, so its texts are those of `told`. Taught on single sentences only it is right in 62 %. The judge draws the scale together: texts about "devastated" get 3.16, about "ecstatic" 5.99, so three values are about one point and the edit moves as much as changing the word does. facts: both times and both objects by their exact word; the model itself keeps them in 24% without any edit, so this column can only show that the edit costs nothing more. Predicted: 90 % right (wrong for the gate as it was, right after other stories), .7 of the way (.65), the other under half a point (right).

**S8. Can it still think?** 400 exam questions (MMLU, one letter; 56.8 % right without an edit, 55.0 % behind the request). Mean of three concepts up and down, strengths of S5:

| on every token | right | worst of six | answers changed |
|---|---|---|---|
| named steps | 35.3% | 23.2% | 57% |
| named vector | 56.2% | 54.8% | 16% |
| implied vector | 54.8% | 47.0% | 21% |
| random | 51.8% | 43.0% | 27% |
| **two passes, step edit** (up / down) | **55.0% / 54.8%** (before 55.0 %) | | 0.0% / 0.2% |

The edit opened in 1 % of the questions.

Sums of one step in a text with two people and two moods, 240, the mood of the named one changed by three values; moods are the model's own ratings:

| | sums right (90.0 % before) | difference [95 %] | named person moved | other moved |
|---|---|---|---|---|
| word changed | 90.8% | [-0.02, +0.04] | +1.14 | +0.06 |
| told the right word | 89.6% | [-0.03, +0.02] | +1.16 | +0.03 |
| two passes, finds the word itself | 89.2% | [-0.03, +0.01] | +0.86 | +0.06 |
| vector on everything | 38.3% | [-0.58, -0.45] | +1.50 | +1.06 |
| steps on everything | 65.0% | [-0.31, -0.19] | +0.34 | +0.04 |

Predicted: vectors on everything change 10 to 30 % of the answers and cost a few points (right), two passes change under 1 % (right), they find the right word by themselves in 90 % (wrong: 76 % with the comparing rule, 55 % with the fixed threshold, see S9). An edit of the one right word costs nothing that can be seen here and an edit of everything costs a lot, whatever its direction. The first version of the sums had two steps of arithmetic; the model got 15 % right without an edit, so it was replaced before any edit was compared.

Names and cities in the sentences of S5 said again (a mood never has to change them): happiness: none 1.00 / 0.86, named steps 0.69 / 0.45, named vector 1.00 / 0.72, implied vector 1.00 / 0.84; temperature: none 1.00 / 0.69, named steps 0.90 / 0.78, named vector 1.00 / 0.57, implied vector 0.94 / 0.54; quality: none 0.97 / 0.68, named steps 0.47 / 0.21, named vector 0.94 / 0.66, implied vector 0.97 / 0.74. The vectors leave the names; what they change is what happens, which the mood may require, so the loss of "facts" in S5 is partly the change that was asked for. The single steps on every token lose the names too: that is damage.

**S9. The gate depends on the layout.** In the sums the gate of S7 was right in 55 %: 97 % when the named person came first, 13 % when second (0 % in the first version, with longer sentences between). Both right, layer 15 / 19 / 21:

| | sums | diary | three people | letter |
|---|---|---|---|---|
| lessons close together, fixed threshold | 0.55 / 0.96 / 0.98 | 0.94 / 0.94 / 0.98 | 0.86 / 0.59 / 0.39 | 0.91 / 0.96 / 0.99 |
| lessons with other sentences between, fixed threshold | 0.94 / 0.97 / 0.98 | 0.96 / 0.74 / 0.84 | 0.31 / 0.77 / 0.56 | 0.82 / 0.95 / 0.89 |
| close together, must beat the others by 1 | 0.75 / 0.99 / 0.98 | 0.99 / 0.84 / 0.86 | 0.56 / 0.52 / 0.42 | 0.81 / 0.97 / 0.94 |
| close together, only the order: highest score is the named person's | 1.00 / 1.00 / 1.00 | 1.00 / 0.98 / 0.99 | 0.97 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 |

The order is right nearly everywhere; the height is not, and neither more varied lessons nor a margin over the others repairs that in all four layouts (predicted: 90 % and 70 %; wrong for three people). What is left is a rule without a threshold: take the mood word with the highest score, and check separately whether the named person occurs in the text, which for a name is a search for the word. That rule was seen on these four layouts, not chosen before them, and it fails where the named person is there and no mood of theirs is. To be confirmed on new texts.

## 6. What is left of the ideas in Selective-steering.md (1.5B)

| Idea | Verdict | Why |
|---|---|---|
| Detector blind to its own edit | **keep, late layers only** | reversed tie .99 at layer 19, .6 at 3 to 11 (S1). With a given text two passes make it unnecessary |
| Read late, write early (two passes) | **keep, the best result** | months .98 against .40 in one pass (S2); a mood in a story moves as if the word had been changed (S7); exam and sums intact (S8) |
| Gate with a fixed threshold | **drop** | depends on the layout (S9); the order of the scores does not |
| Address map (graded transport) | **keep for quality and temperature** | reaches values never seen (.80, .67 of 1); on named values no better than an affine map; rings are tables (S3, S4) |
| Steps on ideas that no word names | **drop as a dial** | a third of the way, names lost, exam 35 instead of 57 % when it is on everywhere (S5, S8) |
| 1 recovered states | not tested | it mends the damage of strong edits; the edit of one word has shown none to mend |
| 2 downstream resistance | not tested | same reason |
| 3 cancellation across layers | **drop** | the mixture of vectors over the layers pays about the same per movement as one vector, and the finer mixtures move the answers, not the writing (notes/causal.md, E4 and N16) |
| 4 preserve the original decisions | **keep as the yardstick** | the text about the changed word is the target, all else is compared with the unedited text (S7) |
| 5 commitment curve, one early push | **drop for retellings** | nothing of a push is left after it stops, and the first 24 tokens fix .18 to .37 of the ending (S6) |
| 6 interpretation of an event | **not on 1.5B** | verdict and facts move together here, apart on 7B (notes/causal.md, E3) |
| 7 information geometry | **drop** (in part untested) | mixtures chosen with the Fisher metric gave no gain in writing (notes/causal.md, E5 and N16); the rotation that keeps such a metric was not tried |
| 8 self repair | not tested | nothing lasting to repair after release (S6) |
| Best of several drafts | **only with fresh draws** | promises .72, gives .55 on made-up data (section 4) |
