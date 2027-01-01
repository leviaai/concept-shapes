# From what a state says to what an edit does

Started 2027-01-01 12:40 UTC, beside the Paper B benchmark. Nothing here uses the benchmark's final split, and no result of the benchmark's final run was known when the predictions below were written.
Status of each part: **planned** (no code), **written** (code and CPU tests, not run), **run**, **dropped** (code and CPU tests, cut before it ran; see the end).

## Checked before any experiment (derivations and code reading, not results)

- `lens.swap` by a part a is the mirror h - 2 a d (d'h), d the unit contrast of the two lens directions. a = 1 is the exact swap. The strengths tried so far (2, 4, 8, 16) all go beyond it. True, and tested in `tests/test_causal.py`.
- That does not yet say that smaller strengths are better. The old runs mostly chose 8 or 16, the top of the grid.
- `fields.py` holds the affine edit at t = 1 only. The paper (arXiv 2612.33654, appendix C) defines every t through the matrix logarithm, with a smaller rotation where no real logarithm exists. `causal/maths.py` now has both.

## Experiments and predictions

| | Question | Code | Status | Prediction |
|---|---|---|---|---|
| E1 | Does J++ do better at or below the exact swap, centred, or set to the value's place? | `causal/swaps.py` | run on 1.5B | Parts up to 1 at one layer do little (clean < .2 on most concepts); "set" beats "exchange" on scales; a band of layers needs smaller parts |
| E2 | Does a fitted affine step land on the values between its ends? | `causal/halfway.py` | run | Flow beats the scaled step on rings (months, weekdays) and ties on scales; maps fitted on steps of one value beat both |
| E4 | How much control of one trait is left when four others must not move? | `causal/levers.py` | run on 1.5B | 7B keeps a larger part than 1.5B; at full size the mixture leaks less than the plain vector on 7B, and its advantage shrinks from the first-order forecast |
| E5 | Does the Fisher metric choose better mixtures than plain length? | same | run on 1.5B | Lower KL at the same movement, little change in leak |
| E6 | Phrase gradients, effects by distance, clusters weighted by what they do | same | run on 1.5B | "ask" is the most efficient to first order but transfers worst to full size; "say" beats the single-word J++ contrast on tone and style |
| E3 | Evidence apart from judgement: can the verdict move while the facts and the sensitivity to them stay? | `causal/verdict.py` | run | The benchmark's quality vector moves both answers. The split verdict direction moves the other answer less than half as much on 7B, and the ear for facts stays above .8. As a writer it is no better than the dial |
| E7 | Does a forecast of the final degree, given the push, beat a reading of the present one? | `causal/forecast.py`, method `forecast` in `options.py` | forecast run, method not yet | After 4 to 8 tokens state + push beats state alone by .1 to .3 points; the product adds nothing measurable. The planner ties with the open-loop controller |
| E8 | How often does plain sampling already reach the target (best of N)? | `best of 16` in `options.py` | dropped | Targets on the source's own side only. The reader's pick beats every edit in damage and loses in error at the far targets |
| E9 | How far are the edits from the least KL that could do the same? | `causal/cost.py` | run | Ten times or more above the bound everywhere |
| E10 | Can steering be written into the weights? By hindsight: every rated answer is an example of the degree it got | `causal/distil.py` (1.5B) | trained, texts never rated | Smaller error than the same request before training and than the 1.5B controller, at less damage; KL on ordinary text below .02 |
| N1 | Can the safe strength be forecast from the KL it causes, without writing a text? | `causal/cost.py` | run | Within a factor 1.5 for half of the limits, better than one strength for all; the KL at full size better than the curvature at zero |
| N2 | Is a push spread over layers gentler than one push at equal effect? | part of `swaps.py` (band) | run on 1.5B | see E1 |
| N3 | Is a contrast of prompts at the output (logits + w (l+ - l-)) a stronger baseline than any edit of states? Is simply asking, with calibrated numbers? | `contrast`, `asked, calibrated` in `options.py` | dropped | Yes: both reach the far targets on 7B that no edit reaches, with a smaller error than the frozen controllers |
| N4 | Does the damage come from the altered states that later tokens read again (cache), and not from the push itself? | `clean memory` in `causal/ways.py` | dropped | Less damage at equal movement, and less movement at equal strength. In texts of 60 tokens the gain is under .3 points |
| N5 | Is a push that keeps the state's length gentler? | `turn` in `ways.py` | dropped | No difference within the limits: a push of this size changes the length by a few percent |
| N6 | Is a direction taken from what a request does better than one taken from sentences? With a strength for each token? | `prompted`, `prompted, token by token` in `ways.py` | dropped | The direction moves quality further than the benchmark's vector; the strength per token lowers damage a little |
| N7 | Is a vector fitted by gradient on rated answers better than a difference of means? | `learned` in `ways.py` | dropped | Less damage at equal movement, smaller reach |
| N8 | Do some sources go the wrong way? | `causal/wrong_way.py` | run before a prediction was written | see Results |
| N9 | Do two rated examples in the request help? | `asked, examples` in `options.py` | dropped | Better than asking alone, about equal to asking with calibrated numbers |
| N10 | Is pushing the first 16 tokens enough? | `early` in `ways.py` | dropped | Most of the movement at a third of the push; less damage at equal movement |
| N11 | Do a request and a push add up? | `asked and pushed` in `options.py` | dropped | The smallest error of all methods at the far targets on 7B, with more damage than asking alone |
| N12 | Can it be told before writing how far a source can be moved? | `causal/reach.py` (calibration split) | run | Yes in part: the reader's start explains most of it (r about .5 over sources held out), by ceiling and floor; the share of tokens on which the gate opens adds something for politeness only |
| N13 | Ask first, and push only where the text drifts off? | `asked and corrected` in `options.py` | dropped | Smallest error of all on politeness (the request fails at low degrees, the push does not), no gain on quality; damage between asking and pushing |
| N14 | Ask eight times and keep what the reader likes best? | `asked, best of 8` | dropped | .3 points less error than asking once at the same damage; the best method on quality and temperature, no help for low politeness |
| N15 | Show the model its own answer with the reader's number and ask again? | `asked again` | dropped | Less than N14: the reader is off by 1.5 to 2 points, and the model overcorrects |
| N16 | Do the mixtures of E4 change what is written, or only the answers to the questions they were made from? | `causal/written.py` | run on 1.5B | Half of it survives: the mixture still leaks less than the plain vector in written letters (by a third, not by five sixths), and moves the trait less than it moves the answers; without the questions' own gradients the result is the same within the intervals |
| N17 | Do single steps show in what the model writes? | `causal/steps_written.py` | run on 1.5B and 7B (prediction written after two example texts of 1.5B) | The state of the word itself is exchanged, early, so the text should follow: months and weekdays .8 or more, scales .6 or more when the sentence is said again, less (.4) in the next two sentences of the story |

N4 to N11 come from a second look at the literature (12:54 UTC), also written down before they were run, except N8; N10 and N11 from a third search, added at 12:56 UTC. The second second half of the predictions (E3, E7 to E10, N1, N3) was added at 12:44 UTC, before any of these parts was run.

N13 to N15 were added at 14:27 UTC, after the benchmark's final result was known: there asking won on quality and failed on low politeness, and pushing the other way round. They are tried on the development sources, not on the final ones, so a gain here would still need a test on new sources. That test is ready (`causal/confirm.py`, written 14:28 UTC, before any rating of these methods): 44 new sources a concept and new wordings, the rule that picks the winner from the development table is in the code, and it is run once. Expected: a winner that asks (N14 or N13), ahead of asking once by .1 to .3 points and of the benchmark's feedback controller by .3 or more, with less damage than the controller.

## Rules

Layers, strengths and ranks are chosen on validation items, numbers come from test items of the older benches (`shapes/steer.py`, `shapes/protect.py`). `options.py`, `forecast.py`, `cost.py` and `distil.py` use the benchmark's fit, calibration and development sources, never the final ones. Those benches were inspected before, so everything here is exploratory. A first-order number (gradient, Fisher) is a forecast, never a result: only the edits run at full size count.

## Literature behind N4 to N9 (read in part: abstract, method, the passages named)

- Kang et al., arXiv 2605.10664: steered states pile up in the key-value cache; with a clean cache their answers stay coherent. Mostly shown over ten turns of dialogue.
- Heyman and Vandeputte, arXiv 2605.03907: a prompt moves some tokens strongly and most hardly at all; strengths per token, read from the state, imitate it better than one constant.
- arXiv 2606.06735 (angle and length): the concept sits in the direction of a state, but strictly keeping the length at large angles hurts perplexity. 2602.08169 argues for keeping it.
- Tan et al., arXiv 2407.12404, and Braun et al., arXiv 2505.22637: per-example effects vary, up to half of the inputs can go the wrong way.
- Wu et al., AxBench, arXiv 2501.17148: prompting beats every steering method there. So asking, asking with calibrated numbers and asking with examples are baselines here.
- Skifstad et al., arXiv 2604.19018 (linear-quadratic control over the layers) and Nguyen et al., arXiv 2510.04309 (proportional, integral and derivative terms): **not tried**. The benchmark's feedback runs over tokens, theirs over layers.
- arXiv 2511.21140 and 2601.05420 (correcting a judge with human labels): **not done for the benchmark's texts**, which no person has rated.
- arXiv 2505.24859 (steering, prompting and both, on summaries): both together give the strongest control, with the best trade-off at moderate strengths.
- Sadeghi and Becker, arXiv 2611.19499, and arXiv 2606.24952: the direction that detects best is seldom the one that steers best. `levers.py` measures both for every candidate.
- Kong et al., PRE-Control, arXiv 2510.12121: a value function on the states predicts the final intensity of a partial text, and its gradient is the edit. `forecast` is the same thought with the push as an input and no gradient.
- Conditional steering (CAST, arXiv 2409.05907; per-token scaling, 2512.03661): the benchmark's gates are of this family.
- Training a model so that steering costs less on harmless inputs (KL-then-steer, arXiv 2406.15518) and features of sparse autoencoders as directions: **not tried**.

## Results

**N8** (calibration split, Nano's ratings). Of 32 sources a concept, 0 to 6 % on 7B and 3 to 9 % on 1.5B have a negative rank correlation between strength and degree; shuffled ratings give 36 to 48 %, and no single source is firmly against. What happens far more often is nothing: 3 to 31 % on 7B and 9 to 25 % on 1.5B do not move at all.

**E9, 1.5B** (calibration split, 32 sources a concept). Wherever a push changes the share of high or low texts by 30 points of a hundred or more, it spends 24 to 121 nats on the answer; a model that changed only that share would need 0.2 to 0.6. So the edits are 90 to 190 times above the bound (7 cases, median 130), more than the ten times expected. What the bound does not say: that an edit of states could get near it. Sampling again until the degree fits does, and pays with texts thrown away (E8). Past the end of the curve more push costs nats and moves nothing (quality at +8.7: 150 nats, fewer high texts than without). In 334 answers the saved text was cut into tokens a little differently than when it was written; the push was spread over them.

**N1, 1.5B** (limits of the pilot, three concepts to fit, the fourth to test). Typical error of the forecast limit: a factor 1.24 to 1.27 from the KL, 1.31 from the vector's length, 1.36 from one strength for all. Within a factor 1.5 as expected, but the lead over doing nothing clever is small, and the curvature at zero does as well as the KL at full size. The forecasts hardly order the limits (r .16 to .34): not a replacement for a pilot.

**N12** (calibration split, every source forecast from the others; skill 0 = no better than the concept's mean, 1 = perfect). Range = mean rating at the three strongest pushes up minus down.

| | 7B | 1.5B |
|---|---|---|
| range, from where the source starts | -0.07 (-0.12 to -0.02) | -0.06 (-0.13 to 0.00) |
| range, from the share of tokens on which the gate opens in one plain answer | **+0.29** (0.15 to 0.41) | **+0.22** (0.07 to 0.35) |
| where it ends when pushed up, from the start | +0.07 (-0.03 to 0.17) | +0.35 (0.19 to 0.46) |
| where it ends when pushed down, from the start | +0.15 (0.00 to 0.29) | +0.37 (0.21 to 0.50) |

Not as expected. The start tells where a text ends, more so on 1.5B, but not how far it can be moved. How far follows the gate, above all for politeness on 7B (skill .61; 41 % of its sources move by less than a point) and happiness; for temperature nothing known beforehand helps. Half of the same ratings agree with the other half on the range with r = .13 to .71, so part of what is missing is noise of single texts. The gate decides how much push a text gets at all: this says that the detector, and not the concept, sets the range for many sources. It does not say that opening it more would help: always open, politeness was worse on the final split (3.53 against 2.91), inside narrower limits.

**E7, the forecast alone, 7B** (fitted on calibration sources, read on development sources; mean error in points of 9 over the four concepts). Whether a controller that plans with it writes better is a separate run.

| tokens written | reader as it is | from the push | from the state | both | both, with their product |
|---|---|---|---|---|---|
| 4 | 2.60 | 2.82 | 2.89 | 2.67 | 2.68 |
| 8 | 2.40 | 2.82 | 2.78 | 2.61 | 2.53 |
| 16 | 2.21 | 2.82 | 2.53 | 2.48 | 2.43 |
| 32 | 1.96 | 2.82 | 2.14 | 2.13 | 2.02 |

On 1.5B there are no development ratings; held-out calibration sources, after 8 tokens: from the state 2.60, both 2.48.

**E3, 1.5B** (constructed reviews: facts crossed with verdicts; each direction pushed until its own question has moved by half of the gap the texts make). The two cannot be parted in this model. The verdict direction moves the verdict by 2.0 points and the judgement of the facts alone by 2.0 as well, and making it blind to the facts (`split`) changes nothing. The benchmark's quality vector parts them best (+2.1 and +1.0). The ear for the facts stays: the answers follow the number of good facts as much as before (1.0 to 1.1). Random pushes of the same size move either answer by 0.1 to 1.5 points.

**E3, 7B.** Here they can be parted. The verdict direction made blind to the facts moves the verdict by 0.86 points and the judgement of the facts by 0.01; the benchmark's quality vector 0.85 and 0.20; random pushes of that size up to 0.2. The price: the verdict then hears less of everything, the answers follow the number of good facts at .79 and the verdict words at .51 of the former slope. So part of what looks like moving a verdict is deafness to it. Some directions never moved their own question by half of its gap within the strengths tried (`not_reached` in the file). Predicted: both, the vector moving both answers and the split direction less than half as much. Right for 7B, wrong for 1.5B, where nothing parts them.

**E2, 1.5B** (test sentences; cyclic: share of exact hits, scales: share of the distance covered; maps fitted on steps of three values, asked for parts of them).

| edit | months +1, +2, +3, -3 | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| a part of the fitted step, straight | .00 .07 .72 .00 | .00 .00 1.00 .00 | .12 .60 .62 .03 | .16 .33 .84 .05 | .25 .59 .93 .01 |
| the same map along its flow | .00 .43 .72 .68 | .00 .00 1.00 1.00 | .06 -.21 .69 .83 | -.18 .11 .92 .92 | .00 .49 .56 .63 |
| **fitted on steps of one value, repeated** | 1.00 .99 .94 1.00 | 1.00 1.00 1.00 1.00 | .53 .70 .65 .79 | .88 .92 .96 .94 | .91 .97 .98 .96 |
| fitted on exactly that step | 1.00 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 | .53 .70 .68 .75 | .88 .92 .96 .95 | .92 .96 .98 .97 |

The flow knows the way back, which the straight version does not. But in between neither lands on the values between the ends: a map taught January -> April has no reason to pass through February, as the advice warned. What works is to teach neighbouring steps and repeat them: as good as a map of its own for every distance, forwards and backwards. Predicted: flow ahead on rings (only months at two thirds), level on scales (no, behind at two thirds), steps of one value ahead of both (yes, by far).

**E1 and N2, 1.5B** (test sentences; clean = reached, with name, city and the rest intact; part 1 = the exact swap).

| one layer, best part | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| J++ directions, parts up to 1 | .08 | .00 | .02 | .20 | .00 |
| J++, exchange, larger parts | .69 | .75 | .28 | **.64** | .41 |
| J++, centred, larger parts | .88 | .85 | .16 | .45 | .63 |
| J++, set to the value's place, in both directions of the plane | .83 | .95 | **.39** | .45 | **.71** |
| directions from mean states, parts up to 1.25 | 1.00 | 1.00 | .74 | .95 | .98 |

The algebra of the advice holds, its guess does not: with J++ directions every part up to the exact swap does next to nothing, and the best parts lie at 4 to 16. With directions from the mean states of the same words the exact swap is right (best at .75 to 1.25). So the old strengths were not too large for what they pushed; the lens direction holds only a small piece of what separates two values, and a large part makes up for it. Setting the place beats exchanging on happiness and quality and loses on temperature. A band of layers needs smaller parts (.25 to 1) and with J++ is worse everywhere.

**E4 to E6, 1.5B** (test letters; leak = mean shift of the four other answers, points of 9, where the trait moves about .7 gaps).

| | feeling | tone | hurry | style | certain |
|---|---|---|---|---|---|
| plain vector | .88 (moved .32) | .47 | .92 | .15 | did not get there |
| mixture of vectors over the layers, others held | .44 | .16 | .58 | .07 | .32 |
| mixture of all directions, Fisher metric, others held | .22 | .07 | .04 | .02 | .11 |
| the same, held letter by letter | **.15** | **.04** | **.03** | **.02** | **.07** |
| the same, nothing held | .69 | .65 | 1.17 | .29 | 1.43 |

This model was thought to mix its traits (README, section 11). In its answers it does not have to: 52 to 99 % of the best efficiency is left when the other four are held, and the full-size edits keep the promise. Caution: the mixtures contain the gradients of the questions that they are then judged by, and their KL on ordinary text is close to zero (.001 to .05), which fits an edit that reaches the answer more than the letter. N16 asks what the model writes. Predicted: 7B keeps more than 1.5B (open), the advantage shrinks at full size (hardly), Fisher gives less KL with little change in leak (yes for the vectors: half the KL, the same leak or more).

**E9 and N1, 7B.** Where a push moves the share of high or low texts by 30 points or more it spends 41 to 484 nats, 170 to 1,280 times the bound (15 cases, median 480; 1.5B: 90 to 190, median 130). The safe limit: typical error a factor 1.17 from the KL at full size, 1.20 from a share of the state's length, 1.30 from one strength for all; r = .63. Better than on 1.5B and here as predicted, still a first guess and no replacement for a pilot.

**E2, 7B: single steps hold** (the model's answers about test sentences; 1 = the asked-for value, or the whole way on a scale; +3 is what `scaled` and `flow` were fitted on).

| | months +1, +2, +3, -3 | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| fitted on +3, a part of it in a straight line | .00 .04 .73 .00 | .00 .00 1.00 .00 | .05 .60 .89 -.04 | .06 .65 .89 .01 | .16 .53 .66 .06 |
| fitted on +3, along the flow | .00 .12 .73 .68 | .00 .00 1.00 1.00 | .06 .75 .89 .81 | .12 .46 .95 .89 | .05 .39 .61 .41 |
| **fitted on +1, run one, two, three times, or back** | .93 .96 .96 .98 | 1.00 1.00 1.00 1.00 | .84 .93 .94 .95 | .92 .95 .97 .95 | .98 .99 .99 .99 |
| fitted on the asked-for step itself | .93 .97 .97 .98 | 1.00 1.00 1.00 1.00 | .85 .93 .93 .96 | .92 .95 .96 .95 | .98 .99 .99 .99 |

One edit, fitted on neighbours, gives every distance and the way back as well as an edit made for each. The same on 1.5B except happiness (.53 to .79). Two limits: every value was among the examples, so this is no claim about values never seen; and it is the model's answer to a question, which N16 shows can part from what it writes. N17 (`causal/steps_written.py`) asks for the writing.

**N16, 1.5B: in written letters the best mixtures do almost nothing** (32 test letters a trait, said again while the edit acts on the letter; judge OLMo-2-7B; at the strengths chosen on the model's own answers). moved: 1 = the distance between retellings of the two kinds of letters; leak: points of 9.

| mean of tone, hurry, style, certain | moved | leak |
|---|---|---|
| plain vector | .44 | .32 |
| vector without the other traits (`split`) | **.58** | .32 |
| mixture of vectors over the layers, others held | .28 | .18 |
| mixture of all directions, held letter by letter | -.05 | .14 |
| mixture without the questions' own gradients | .18 | .26 |
| random push of the vector's length | -.08 | .23 |

The prediction (half of the gain survives) was wrong for the mixtures of all directions: they moved the ANSWERS .57 to .85 and move the writing no more than a random push. An edit can reach the answer to a question without reaching what the model would say, so E4 to E6 show control of answers, not of behaviour. The mixture of vectors is the only one with a hint of a real gain: on hurry it moves .42 [.21, .62] with a leak of .20 [.09, .51], the plain vector .44 [.23, .64] with .46 [.24, .71]; intervals overlap. Limits: 1.5B's unedited retellings do not pass on `feeling` at all (judge: chance), so it is not counted (rule set after seeing the ratings); `certain` is moved by no edit; 32 letters, one judge. The mixtures of all directions push far more softly (KL .001 to .05 against .03 to .44), so the check was run again at two and four times the strength.

| mean of tone, hurry, style: moved / leak / facts kept | x1 | x2 | x4 |
|---|---|---|---|
| plain vector | .57 / .36 / -0.7 | 1.01 / .78 / -1.7 | .95 / .74 / -2.6 |
| mixture of vectors | .41 / .20 / -0.4 | .84 / .72 / -1.4 | .88 / .95 / -2.7 |
| mixture of all, letter by letter | .01 / .10 / -0.1 | .11 / .10 / -0.2 | .21 / .26 / -0.4 |
| mixture without the questions' gradients | .28 / .21 / -0.1 | .41 / .24 / -0.5 | .48 / .59 / -1.4 |

Weakness is not the reason. The mixtures of all directions stay put at any strength, and the mixture of vectors pays for movement about what the plain vector pays. Doubling any push that works costs facts (1 to 4 points of 9 on tone and hurry). **This line is closed**: minimum-disturbance mixtures separate traits in 1.5B's answers, not in its writing. Not tried on 7B.

**N17: single steps show in the writing.** 8 test sentences for every value; score 1 = the text names the wanted value (months, weekdays) or reads like the model's own text about it (scales, read by OLMo-2-7B), 0 = as without the edit. Layer and rank as chosen on the model's answers.

| written text, +1 +3 -3 | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| 1.5B, said again, **single steps** | 1.00 0.98 0.99 | 1.00 1.00 1.00 | 0.65 0.83 0.86 | 0.45 0.79 0.78 | 0.74 0.91 0.96 |
| 1.5B, said again, part of a step of three | 0.00 0.70 0.00 | 0.00 1.00 0.00 | -0.11 0.80 -0.04 | -0.08 0.64 -0.23 | 0.19 0.82 -0.17 |
| 1.5B, said again, mean vector | 0.00 0.00 0.00 | 0.00 0.00 0.00 | 0.01 -0.07 0.02 | -0.01 -0.20 0.25 | -0.58 0.55 0.22 |
| 1.5B, next two sentences, **single steps** |  |  | 0.51 0.71 0.76 | 0.57 0.81 0.47 | 0.47 0.84 0.70 |
| 1.5B, next two sentences, part of a step of three |  |  | 0.16 0.68 0.02 | 0.23 0.73 -0.11 | -0.07 0.62 0.06 |
| 1.5B, next two sentences, mean vector |  |  | 0.02 0.19 0.04 | 0.01 0.63 0.00 | -0.27 0.23 0.04 |
| 7B, said again, **single steps** | 1.00 0.96 1.00 | 1.00 1.00 1.00 | 0.78 0.91 0.84 | 0.75 0.90 0.67 | 0.83 0.97 0.95 |
| 7B, said again, part of a step of three | 0.00 0.72 0.00 | 0.00 1.00 0.00 | 0.07 0.89 0.25 | 0.16 0.79 0.09 | -0.18 0.61 0.07 |
| 7B, said again, mean vector | 0.00 0.00 0.00 | 0.00 0.00 0.00 | -0.00 -0.14 0.14 | -0.03 0.02 0.07 | 0.09 0.51 0.07 |
| 7B, next two sentences, **single steps** |  |  | 0.49 0.76 0.72 | 0.65 0.72 0.72 | 0.75 0.79 0.75 |
| 7B, next two sentences, part of a step of three |  |  | -0.10 0.68 0.15 | 0.02 0.55 -0.10 | -0.25 0.14 0.10 |
| 7B, next two sentences, mean vector |  |  | -0.04 -0.01 0.17 | 0.00 0.39 -0.19 | -0.15 0.14 -0.17 |

Said again, 7B: "became sad" is "felt sad" without an edit, "grew melancholy" one step up (gloomy) and "felt satisfied" three steps up (content). "visited us in January": one step "In February", three "In April". Name and city stay in .99 to 1.00 of 7B's sentences; on 1.5B in .63 (months) to .98, where the unedited months keep more. In the next two sentences of the story the change is smaller (.47 to .84) but there. Predictions: months and weekdays .8 or more (yes), scales .6 or more said again (yes but for temperature +1 on 1.5B, .45), about .4 in the story (too low). Limits: the edit exchanges the state of a word that stands in the prompt, so this changes an idea that is NAMED, by a chosen number of steps; it is not a dial for a text that only hints at it. One judge, 8 sentences on two openings, every value was among the fitting examples; one-step distances on the scales are small in the judge's points, so their scores are the least sure. The mean vector had its strength chosen on answers and cannot turn a ring.

**E2 inside Nano** (`causal/halfway_nano.py`, white-box model, test sentences, its own answers; the edit always behind block 4, 10 % of the depth).

| Nano, answers, +1 +2 +3 -3 | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| **single steps, repeated** | 0.92 0.88 0.83 0.83 | 1.00 1.00 1.00 1.00 | 0.51 0.55 0.65 0.82 | 0.79 0.91 0.96 0.94 | 0.77 0.88 0.97 0.93 |
| fitted on the asked-for step | 0.92 1.00 1.00 1.00 | 1.00 1.00 1.00 1.00 | 0.51 0.55 0.66 0.81 | 0.78 0.91 0.96 0.94 | 0.77 0.88 0.97 0.92 |
| part of a step of three | 0.00 0.00 0.67 0.00 | 0.00 0.00 1.00 0.00 | 0.01 0.30 0.44 -0.01 | 0.05 0.56 0.96 -0.01 | 0.06 0.63 0.96 0.06 |
| mean vector | 0.00 0.00 0.00 0.00 | 0.00 0.00 0.00 0.00 | 0.04 0.01 0.00 0.08 | 0.14 0.16 0.31 0.20 | 0.02 0.03 0.04 0.02 |
| an edit that does nothing | 0.00 0.00 0.00 0.00 | 0.00 0.00 0.00 0.00 | 0.02 -0.01 -0.01 -0.00 | 0.01 -0.00 0.00 -0.00 | 0.01 0.00 0.01 -0.00 |

Carries over, less exactly than on 7B: weekdays exact, temperature close, happiness about half to four fifths. Months lose a little with every repetition (.92, .88, .83), where a map made for two or three steps does not. What Nano WRITES under the edit is not tested.

**What single steps do not show.** The maps have rank 11 and no scale has more than 12 values: an affine map of that rank can send any 12 states to any 12 others, so the edit may be a table of pairs rather than a rule "one further", and running it twice then reaches the value after next as a matter of course. What is shown: the push has to depend on the place (one vector for all fails), and the edited state is close enough to a real one to be edited again, to be answered from and, on 1.5B and 7B, to be written from. And the edit acts on a word that stands in the prompt, where changing the word is simpler (README, section 15). Open, and the test that would matter: sentences where no word names the value.

**Cut on 2027-01-01, 15:22 UTC.** Too many branches for one question, and Nano, which is here to be experimented on, spent two hours reading texts. Dropped, unrun: everything built on prompting (N3, N9, N11, N13 to N15, the confirmation in `confirm.py`), best of sixteen (E8), the gentler ways of pushing (N4 to N7, N10), the older reruns. E10 was trained, its texts were never rated. What went on: the mixtures in written text (N16, 1.5B, closed) and single steps (E2 and N17). Written text is read by the small judge (OLMo-2-7B) from here on.
