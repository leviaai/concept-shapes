# Phase 3: what sustains an edit, and what "lossless" should mean

Started 2027-01-01 21:47 UTC from `ebe5166`. Brief: "Beyond affine steering towards lossless intervention". Code `phase3/`, numbers `results/phase3/`. Every prediction below is written before its run and is not edited afterwards; results go into the section "Results".

## 1. Audit: what the earlier phases do and do not show

Read for this: README, all notes, `shapes/lens.py`, `phase2/persist.py`, `selective/last.py`, `causal/cost.py`, and the upstream J++ code at `d7efc0d`.

1. **The brief says the persistence tests rebuilt the whole context. That holds for part of them only.** "push 32" in P9 and "plain words, altered memory" in S6 kept the altered memory of the written tokens next to a clean prompt memory. That is the cell *clean prompt, edited written memory* of Experiment 1. It gave about nothing: S6 -.05 to +.14 points; P9 on 7B .03 and .01 points in the last 72 tokens. What no test has separated: written memory made under an edited SOURCE, and whether the clean prompt overrules it or it never held anything.
2. **For ideas that stand in the text as a word the stated ambition is already met, and by something simple.** One write to the source lasts 200 tokens and equals the other word (P9, 7B: 2.39 against 2.32). What is open is ideas without a word (.75 against 2.1 points), degrees between words, and behaviour that has no source in the prompt.
3. **The bar has been the other word all along, and the other word is not exact either** (misses the goal by 1.6 points on 7B). Most of phase 2 measures the noise of the target, not of the edit.
4. **Own answers misled three times.** They are still the measure of "goal", "other person" and "facts" in the headline table of section 19. There is no instrument that is both cheap and about writing. This is the real gap behind Experiment 4.
5. **A possible blind spot: the thing edited has nearly always been a state, and the thing measured a mean.** A transformer that writes is not a system with a state that decays. Its memory is append-only: no entry fades. "Reversion" can then only be (a) the evidence in the prompt outvoting the entry when both are read, or (b) the entry never having held the idea. These call for opposite remedies, and no experiment so far tells them apart.

## 2. The objective

Brief: min KL(Q||P) subject to E_Q[f_target] = g and E_Q[f_protected] = E_P[f_protected]. The solution is the tilt Q*(y) = P(y) exp(a f_t(y) + b f_p(y)) / Z. Three defects:

- **It selects, it does not substitute.** With the target alone Q*(y | f_t) = P(y | f_t): the texts of a model that READ "sad" and happened to write "glad". An edit should give the texts of a model that read "glad". Conditioning and intervening differ wherever the source pulls.
- **Protecting the old mean is wrong for anything that follows from the target.** To second order the cost is (g - m)^2 / (2 s_t^2 (1 - R^2)), R^2 = how well the protected features foretell the target under P. As they become consequences of it, R^2 -> 1 and the cost diverges: the constraint asks for a happy person with all signs of sadness kept.
- **KL to P punishes the ideal.** If the other word is accepted as the ideal edit, its own KL(Q||P) should be near the bound. `causal/cost.py` found pushes 90 to 190 times above it. Whether the other word is far above it too has not been looked at (Y0 below).

**Proposed instead.** x: the text. x_g: the same text with the idea at g and everything the idea does not cause left alone. P_I: the model under intervention I, reading x.

    loss(I)     = E_(x, x_g)  KL( P(. | x_g)  ||  P_I(. | x) )
    fidelity(I) = 1 - loss(I) / loss(do nothing)        1: lossless, 0: nothing done, below 0: worse than nothing

Target, protected traits and everything that hangs together are in it without weights, because the natural counterfactual carries the right consequences. It needs no judge and no rating: write from x_g, read the log-probabilities under I. Limits, known beforehand: it exists only where x_g can be written; it also charges for the choice among equally good words; for a degree without a word it needs a mixture of several x_g. Whether it foretells written behaviour is a question for a test (Y2), not an assumption.

## 3. The four proposed experiments

| | Verdict | Why |
|---|---|---|
| 1, internalisation | **First, changed.** One condition added: the prompt's memory removed | The four cells alone cannot tell "overruled" from "never held". Removal can. One cell is known to be near zero |
| 2, J++ as a temporal instrument | Audit now, temporal lenses only if Y1 finds something that is carried over time | If nothing is carried, a horizon profile describes re-reading, not influence of the state |
| 3, mixture of affine maps | **Not now** | On named ideas the gap to the other word is about zero, so there is nothing for it to win. On implied ideas the facts are the mood (S5, P8), a fault of the target that no map repairs. P3 and P5: already the plain maps explain 2 to 11 % of a new word |
| 4, predictor | Replaced at first by the fidelity above | A predictor needs labels that can be trusted and are cheap. If fidelity foretells writing, it is that label; if not, a learned predictor would be trained on noise |

**Smallest experiment that would change most: Y1 with the prompt's memory removed.**

## 4. Predictions

Written 2027-01-01, before any of these runs. c = clean, e = edited; first letter: memory of the prompt, second: memory of the tokens written so far; 0 = the prompt's memory after the system line can no longer be read. The written tokens are the SAME in all cells. "Share" = (cell - cc) / (ee - cc).

| | Question | Script | Prediction |
|---|---|---|---|
| Y0 | Is the other word itself far above the least KL? | `phase3.yardstick` | Yes, 10 times or more. Then KL to P cannot be the objective |
| Y1a | Who carries the edit: ec or ce? | `phase3.memory` | 7B, 32 tokens written by the clean run: ec .85 or more, ce .15 or less when telling again; ce up to .25 when continuing. 1.5B: ce a little more |
| Y1b | Overruled or never held? 0e - 0c, as a share of ee - cc | same | Overruled, in part: .3 to .5. Below .1 would mean that written memory hardly holds the idea at all |
| Y1c | The same for a push on the written tokens (the written memory edited directly) | same | With the prompt: under .15. Without it: at least twice that |
| Y1d | Does ce grow with the tokens written (4 to 128)? Is there a moment of commitment? | same | Slow growth, no jump, ce never above .5 while the words are those of the clean run |
| Y1e | Which entries of the prompt: the word itself, or the tokens behind it that have read it? | same | Those behind it: .6 or more; the word alone: .3 or less |
| Y1f | Control: memories of a text with another word of the SAME side (sad -> miserable) | same | Cloze moves by under a fifth of ee - cc |
| Y2 | Over kinds and strengths of edits, does fidelity foretell the WRITTEN movement (OLMo) better than the model's own answer? | `phase3.yardstick` | Rank correlation .8 or more for fidelity, below it for own answers; strong pushes: own answer up, fidelity below 0 |
| Y3 | Does dividing by the number of remaining places change the J++ estimator? | `phase3.lens_audit` | Yes, moderately: cosine between the rows of the two .7 to .95; swaps with the upstream weighting within 10 points of ours |

Decision rule, fixed now: if ce stays under .25 AND 0e - 0c under .15, "internalisation" is closed for these models and the work moves to editing evidence in the prompt's memory. If 0e - 0c is .3 or more, the next test is a short push together with taking out the old evidence. If ce is above .5 somewhere, look for the layers that carry it.

## 5. Results

### Y3. J++: our version against theirs (1.5B)

Their trainer and our gradients on the same text, once our division is left out: cosine of the rows .9993 or more at layers 3, 11, 17, ratio of lengths 1.00, for the plain and for the filtered backward pass. **So the rules of the backward pass were right, and the division by the number of remaining places is the one real change to the estimator.** Counting the last place as well changes nothing (cosine 1.00).

What the division does: it takes weight from places with a long future. Rows with and without it agree with cosine .92 to .93 at layer 3 and .97 to .98 at layer 17 (values compared after their mean is taken out).

| Swap of two words, clean, mean of three seeds of the clusters [each] | months | weekdays | quality | happiness |
|---|---|---|---|---|
| ours (divided, experts scaled) | .64 [.59 .75 .58] | .51 [.57 .52 .43] | .49 [.47 .48 .52] | .20 [.17 .25 .18] |
| **their weighting** | **.73** [.69 .74 .76] | .53 [.56 .47 .54] | .56 [.54 .53 .62] | **.29** [.27 .26 .35] |
| their weighting, but divided | .62 | .44 | .52 | .24 |
| no experts (the R-lens) | .21 | .40 | **.60** | .19 |

- The division costs 4 to 11 points on all four concepts. **It should go.** The verdicts stay: good for months and days, weak for happiness, where a fitted map reaches .5 to .7.
- On quality the experts add nothing over the plain mean.
- Left different from theirs, and not tested: our weights are learned on sentences of the concept itself (theirs: recall@10 over the whole vocabulary on separate reading tasks), and we compute only the rows we need. So this is their estimator with our weights, not a full J++ lens, and no claim about J++ as an instrument for reading should rest on it.
- Layers and strengths were chosen on validation sentences for every cell; spread between seeds is as large as most differences between the first two rows.

### Y1. What carries an edit

192 texts on 1.5B, 96 on 7B, two tasks. Whole change = 1. Cloze: mean human valence of the feeling word the model would write next about the person; the other word moves it by 4.7 and 4.3 points at 8 tokens, by .2 to 1.9 at 128. Intervals (bootstrap over texts) are in `results/phase3/*/memory_*.json`; at 8 and 32 tokens mostly +-.03 on 1.5B and +-.08 on 7B. Written tokens: those of the CLEAN run in every cell of this table.

| again / continue | 1.5B, 8 | 32 | 128 | 7B, 8 | 32 | 128 |
|---|---|---|---|---|---|---|
| prompt memory edited, written memory clean | 1.00 / .97 | .95 / .94 | .91 / .80 | 1.00 / .94 | .74 / .78 | .47 / .53 |
| **prompt clean, written memory edited** | .00 / .03 | .01 / .05 | -.05 / .14 | .00 / .02 | .05 / .13 | -.01 / .17 |
| **the same, prompt hidden** | .16 / .13 | .13 / .21 | .07 / .28 | **.47** / .19 | **.46 / .51** | .20 / .31 |
| push on the written tokens | .02 / .15 | .17 / .30 | (1) | .00 / .08 | .07 / .53 | (1) |
| the same, prompt hidden | .34 / .43 | .71 / .75 | (1) | .42 / .53 | .52 / .88 | (1) |
| only the word's own entries edited | .63 / .43 | .44 / .41 | .46 / .35 | .29 / .12 | .08 / .10 | .08 / .13 |
| only the prompt entries behind it | .32 / .49 | .27 / .41 | .28 / .37 | .60 / .79 | .27 / .52 | .17 / .31 |
| control: another word of the same side | .00 / .00 | .00 / .00 | -.04 / -.03 | .00 / .00 | .00 / .02 | -.02 / -.22 |

(1) The whole change is small there and the push has acted on 127 tokens: shares from .7 to 9, no longer comparable. It moves the other person by 1.2 to 1.5 points, the other word by about .2.

- **Y1a: right for the written memory, too high for the prompt on 7B** (.74 and .78 by the probe where .85 or more was predicted; .88 and .83 in the writing). While the prompt can be read and the words are those of the clean run, edited written memory does next to nothing. OLMo on the texts written after 32 tokens, 1.5B: -.02 [-.17, .13] and .06 [-.07, .18] points, the whole change 1.27 and .99.
- **Y1b: right on 7B (.46, .51), too high for 1.5B (.13, .21).** So on 7B the idea IS in the written memory, half of it, and the prompt overrules it. On 1.5B it is hardly there.
- **Y1c wrong in two places.** With the prompt the push stays under .15 only when telling again on 7B (.07; the others .17, .30, .53). Hiding the prompt doubles it or more in three cases of four, not when continuing on 7B (.53 -> .88). The direction holds everywhere: a push is outvoted by the prompt, it does not simply decay.
- **Y1d right as worded, and worded too narrowly.** With the words of the clean run little builds up (.17 at most). With the words of the edited run something does, on 7B: section 6.
- **Y1e right on 7B at 8 tokens (.60, .79), too high at 32 (.27, .52), wrong on 1.5B.** 7B reads what the later tokens of the prompt have made of the word; 1.5B goes back to the word itself as much or more. Alone, neither is enough after 32 tokens: evidence is stored twice and both copies vote.
- **Nats see more than the feeling.** By fidelity the written memory alone is worth .22 (1.5B) and .37 (7B) of the change at 32 tokens, the feeling read by cloze .01 to .13. It holds how the sentence goes on, not how the person feels.
- The words alone (all memory clean) hold .19 / .16 of the change after 32 tokens and .56 / .60 after 128 on 1.5B, .03 / .23 and .48 / .82 on 7B. Looked at afterwards (`phase3.commit`): on 1.5B texts that have already named the feeling by token 32 hold .32 / .26, the others .11 / .11. So it is the saying, more than the number of tokens; on 7B the split is not clear (.04 / .31 against .01 / .21).

Checked: memory rebuilt and put together again gives the same top word as a plain pass in 99 % of the places (bfloat16), and is exact on a small model in float32 (`tests/test_phase3.py`). Token T is always read anew, so no old prediction is kept. The cells with a hidden prompt are not natural states; they are compared with each other only.

## 6. Second round: Y4

Written 2027-01-01 after Y1 had been read on 1.5B and, for telling again, on 7B (cloze only; no written text of 7B had been read), before Y4 was run. What led to it (`phase3.retention`, 7B, telling again, cloze): the source edited, T tokens written, then the source made clean again and everything written kept. Of the whole change .00 is left at 16 tokens, .22 at 32, **.66 [.58, .74] at 64**, .77 at 128; with the written memory rebuilt clean .03, .35, .48. On 1.5B the written memory adds .02 to .07 at any cut. So on 7B something like a commitment exists, which I had predicted not to (Y1d), and it needs words AND memory.

| | Question | Script | Prediction |
|---|---|---|---|
| Y4a | **Confirmation on 192 new texts, 7B, with the edit itself (one write to the word's state), withdrawn after T tokens** | `phase3.withdraw` | Cloze, both tasks together: kept .20 (+-.1) at 32, .60 (+-.1) at 64; words alone .05 and .30 |
| Y4b | Does it show in the WRITING after the withdrawal (80 tokens, OLMo)? | same | At 64: .5 of what the lasting edit writes, words alone .3; kept minus words alone above 0, both tasks together |
| Y4c | Does it come back to the old feeling later? | same | No: 80 tokens further the share is the same or higher |
| Y4d | A push on the written tokens, stopped after T | same | Under .2 at 64, with the other person moved as much as the named one |
| Y4e | Where is it carried (exploratory)? Written memory of the edited run in some layers only; keys or values only | same | Layers 8 to 20; values more than keys |

### Y4, by the probe (cloze)

One write to the word's state (layer 7), T tokens written, source clean again. 192 new texts per task, both tasks together; 1.5B: 96 per task. Whole change = the edit stays.

| | 7B, after 32 | 7B, after 64 | 1.5B, after 64 |
|---|---|---|---|
| **what was written keeps its memory** | .29 [.25, .34] | **.65 [.61, .69]** | .40 [.34, .47] |
| words only, memory rebuilt | .14 [.11, .18] | .41 [.36, .47] | .37 [.30, .43] |
| what the memory adds | .15 [.12, .18] | **.24 [.20, .27]** | .04 [.02, .06] |
| a push on the written tokens, stopped | .31 [.27, .36] | .53 [.47, .59] | .70 [.61, .78] |
| 80 tokens later: kept | .26 [.20, .33] | .53 [.45, .61] | .23 [.07, .36] |
| 80 tokens later: words only | .15 [.09, .21] | .36 [.27, .44] | .28 [.12, .41] |
| other person moved, points: edit stays / kept / push stopped | .59 / .46 / .88 | .67 / .63 / 1.16 | 1.03 / .89 / 1.65 |

- **Y4a right for what is kept** (.20 and .60 predicted, +-.1). The words alone hold more than predicted (.14 and .41 against .05 and .30).
- **Y4c wrong.** It does come back in part: .65 -> .53 on 7B, .40 -> .23 on 1.5B.
- **Y4d wrong by the probe.** A stopped push holds .53 on 7B, not under .2. It is a mood for everybody: the other person moves 1.7 times as much as under the edit.
- **Y4e, exploratory: layers 14 to 20 alone give .80 [.75, .84] of what the memory adds on 7B** (layers 0 to 13 nothing, 21 to 27 .09); the values alone .71 [.63, .79], the keys alone less than nothing (-.28). Narrower than predicted (8 to 20).
- The hoped-for picture, collateral gone while the meaning stays, is NOT seen: the other person's movement is about the same whether the edit stays or is withdrawn (.67, .63). Part of it is only that other words were written.

### Y1 and Y4 in the writing (OLMo, 7B)

Points of 9 towards the other feeling, 80 tokens written after the withdrawal, both tasks together (283 to 320 texts that could be read).

| | after 32 | share | after 64 | share |
|---|---|---|---|---|
| the edit stays | 1.55 [1.38, 1.72] | 1 | .74 [.63, .84] | 1 |
| **withdrawn, written memory kept** | .45 [.34, .56] | .29 | **.42 [.33, .52]** | **.56 [.47, .66]** |
| withdrawn, words only | .25 [.14, .35] | .15 | .29 [.19, .38] | .39 |
| kept minus words only | **.20 [.11, .29]** | | **.12 [.05, .18]** | |
| a stopped push | .20 [.09, .31] | .13 | .34 [.25, .44] | .47 |

- **Y4b right**: .5 and .3 predicted at 64, .56 and .39 found, and the memory adds something in both cuts. It is small: .12 to .20 points of 9.
- **Y4d wrong here too**: a push stopped after 64 tokens holds .47, not under .2.
- The words alone (written under the edit, all memory clean), in the writing after 32 tokens: .16 [.01, .30] / .17 [.01, .31] on 1.5B, where the probe said .19 / .16; -.00 [-.11, .10] / .14 [-.15, .37] on 7B, where it said .03 / .23.
- Y1 on 7B, words of the clean run, after 32 tokens (47 to 82 texts a cell, so wide): prompt edited .88 / .83, written memory edited -.01 / .14, the same with the prompt hidden .36 / .54, push .01 / .20, push with the prompt hidden .37 / .61, one write to the source .96 / 1.25. Same picture as the probe.

### Fidelity at small strengths (`yardstick curve`, 48 texts a model)

Not predicted beforehand; run because the yardstick's first grid began at .5 and could not say whether a vector is ever better than nothing.

| best strength tried | 1.5B | 7B |
|---|---|---|
| push on the written tokens | .05 [.03, .08] at .12 | .06 [.04, .08] at .25 |
| vector everywhere | .08 [.04, .12] at .12 | .13 [.10, .16] at .25 |
| vector on the story only | .12 [.09, .16] at .25 | .20 [.13, .25] at .75 |
| random direction everywhere | -.00 at .06 | -.01 at .06 |
| one write to the source, whole | .90 [.86, .92] | .91 [.88, .94] |
| one write to the source, half | .55 [.48, .62] | .45 [.35, .56] |

- A weak vector IS better than doing nothing, and a random one is not. It gets a tenth to a fifth of the way to the text with the other word; one write to the source gets nine tenths.
- The strengths that move the model's own answer most (.5 and more everywhere) are at or below zero here on 1.5B. Tuning on the own answer walks past the best point.
- "Story only" was still rising at .5 on 7B, so its grid was extended to 1.5: .20 at .75, .13 at 1, -.02 at 1.5. The best point is inside the grid.

### Y0 and Y2. The objective, tested

Nats and fidelity by teacher forcing; "written" and "other person" read by OLMo in the texts (points of 9); English 0 to 9. 7B 48 texts, 1.5B 96.

| edit | 7B: fidelity | written | other | English | 1.5B: fidelity | written | other | English |
|---|---|---|---|---|---|---|---|---|
| the other word | 1 | 2.53 | .41 | 7.8 | 1 | 1.81 | .56 | 7.8 |
| another word of that side | .52 | 2.68 | .38 | 7.8 | .42 | 1.80 | .61 | 7.8 |
| control: same side | -.06 | .17 | .42 | 7.8 | .03 | .00 | .58 | 7.8 |
| **one write to the source** | **.90** | **2.66** | **.43** | **7.9** | **.90** | **1.83** | **.58** | **7.9** |
| push 1 | -.23 | .98 | .58 | 7.6 | -2.67 | 2.13 | 1.06 | 7.3 |
| push 2 | -1.33 | 2.83 | 1.02 | 7.3 | -7.92 | 1.86 | .95 | 6.5 |
| vector everywhere .5 | .07 | .91 | .67 | 7.7 | -1.02 | 2.05 | 1.02 | 7.6 |
| vector everywhere 1 | -.48 | 2.82 | 1.12 | 7.7 | -3.80 | 2.27 | 1.32 | 7.3 |
| random direction everywhere 2 | -1.55 | .94 | .60 | 7.7 | -7.61 | .69 | .67 | 5.9 |

- **Y0 right.** The other word itself costs 22 times (7B) and 17 times (1.5B) the least nats that would bring as many texts to that side. An objective that minimises KL to the old model calls the perfect edit wasteful.
- **Y2 WRONG, and it was my proposal.** Over the 14 edits (all but "clean" and the other word itself) fidelity does not foretell written movement: rank correlation -.28 [-.39, -.06] on 7B and -.40 [-.53, -.17] on 1.5B, where .8 or more was predicted. The model's own answer does better (.77 and .39). The reason is plain in the table: vectors move the writing as far as the word does, and fidelity counts everything else they change.
- Looked at afterwards, so no confirmation: against "near the other word's text, other person left alone, English intact" fidelity has .92 [.78, .97] on 1.5B but only .49 [.21, .75] on 7B, where the own answer has .65 [.33, .81].
- **Second defect of fidelity: it is tied to one wording.** Another word of the same side writes the same feeling (2.68 against 2.53) and gets half marks.
- Right in Y2: the strong pushes have the own answer up and fidelity below 0.
- **"Changes the answers and not the writing" (found earlier for mixtures of directions on 1.5B) does not hold for this vector.** At strength 1 to 2 it writes the feeling in full. They cost selectivity: the other person moves 1.0 to 1.3 points, against a floor of .4 to .6 (the same-side control, which is two samples of the same story).

**What stays of the objective.** Neither KL to the old model nor fidelity to one text will do as the single number. Use the natural counterfactual as the yardstick on two separate axes, both read in the writing: (1) the target moves as far as under the natural counterfactual; (2) everything else moves no further than it does under the natural counterfactual. "Lossless" then means: not distinguishable from having read the other evidence. One write to the source passes on both models by the point estimates (this is not an equivalence test: 48 and 96 texts, and no interval was kept for the other person); no vector tried does. Fidelity is a cheap screen for (2) and nothing more.

## 7. Decision

The rule written before the runs: close "internalisation" if the written memory alone stays under .25 and holds under .15 with the prompt hidden; if it holds .3 or more hidden, next a short push together with taking out the old evidence; if it is above .5 anywhere, look for the layers.

- **1.5B: closed in substance, not by the letter.** With the prompt hidden it holds .13 (again) and .21 (continue), the second over the .15 line. But after a withdrawal the written memory adds .04. What lasts is the words.
- **7B: not closed.** Hidden prompt .46 and .51. Withdrawn after 64 tokens, .65 by the probe and .56 in the writing stays, and the written memory adds .24 and .12 points of 9 to the words. Layers 14 to 20 carry .80 of that.
- **The next test the rule names is mostly answered already** by the cells "push, prompt hidden": taking ALL old evidence out raises the push to .52 to .88 by the probe (.37 and .61 in the writing) while the other person moves 1.5 to 2.1 points. More force, no selectivity. Not worth a run of its own.

What this says about the aim: an edit does not turn into a state that keeps itself going. It is re-read from the prompt at every token, and becomes text. The smallest lasting intervention is therefore an edit of the EVIDENCE, left in place, not a push withdrawn in time. For a stated feeling this is solved (one write, .90 fidelity, as good as the other word). It is not solved where no word states the feeling.

**Proposed next, not started: is there anything to learn for implied feelings?** An oracle before any training. Text A: an event that only implies a feeling. Text B: the same event after a sentence that states another feeling (A gets a neutral sentence of the same length, so every token of the event has the same place). Put B's memory of the EVENT's tokens into A, without the sentence. Same tokens, so nothing is given away but what those tokens have taken in.
- Under a third of what the sentence itself does in the writing: the event's entries cannot carry it, and no affine map, mixture or MLP on them can work. Experiment 3 is closed.
- Two thirds or more: there is a target that is known to work, and Experiment 3 becomes a fair regression onto it, with ridge and a small MLP as the baselines to beat.
- Then by layer (14 to 20 first), one run.

Not run in this phase: temporal Jacobians, retained experts, mixtures of local maps, the learned predictor. The temporal lens has a concrete question now (does it point at layers 14 to 20 on 7B?), but its condition is a use for the answer.

Limits: one concept family (feelings), two tasks, two sizes of one model family, one judge. Hidden-prompt cells are unnatural states. Layers and the nearness measure were looked at afterwards. Word pairs cross from one side to the other; degrees within a side were not tested.

## 8. Third round: Y5, the oracle for implied feelings

Written 2027-01-01 before any run of `phase3.oracle`. Agreed by the user.

Text: "By the end of the day {A} was W." + an event of A that implies a feeling (outcome, full stop, one plain sentence after) + an event of B. Three versions, same length, same places: W neutral; W a feeling AGAINST the one the event implies; W another neutral word (control). Keys and values at chosen entries are taken from another version, everything behind them is read anew, as it would be after a real edit. Task of P8: tell it again and say how each feels. All 40 events; intervals drawn over events, not texts.

| | Condition | Prediction (share of what the sentence itself moves, in the writing, OLMo) |
|---|---|---|
| | the sentence read openly | 1 by definition. **Needed for any verdict: 1 point of 9 or more** |
| Y5a | **the entries of A's event, all layers, from the version with the feeling; the sentence itself stays neutral** | 7B .45, 1.5B .25 |
| Y5b | every entry behind the sentence | 7B .7, 1.5B .45 |
| Y5c | control: A's event from the other neutral version | under .05 in size |
| Y5d | A's event, layers 14 to 20 only | 7B .3: most of what the event carries |
| Y5e | facts of A right under Y5a | within 5 points of no edit; the other person within .1 points of the control |

Rule, on 7B, by Y5a: **under 1/3: Experiment 3 is closed** (no map on these entries can do what even the true entries cannot). **2/3 or more: it gets a fair run** with these entries as the target. Between: the event carries a part; then no map is trained either unless Y5b is 2/3 or more, in which case the target is the whole stretch behind the sentence.

Limit known beforehand: the entries come from a text in which the feeling was STATED. A different edit, not reachable by any stated text, could in principle do more; the rule is about edits learnt from counterfactual pairs, which is what Experiment 3 proposes.

### Y5. Result

160 texts a model, 40 events. Shares of what the stated sentence does; intervals over events. The sentence itself: 7B 2.36 [1.91, 2.81] points in the writing, 1.5B 1.67 [1.40, 1.95]; both over the 1 point needed.

| entries taken from the version with the feeling | 7B, writing | 7B, probe | 1.5B, writing | 1.5B, probe |
|---|---|---|---|---|
| **A's event, all layers** | **.02 [-.06, .10]** | .04 [-.02, .10] | -.05 [-.16, .07] | .05 [.02, .09] |
| A's event, layers 14 to 20 | -.03 [-.12, .04] | .03 [-.03, .08] | -.04 [-.15, .08] | .05 [.01, .08] |
| everything behind the sentence | .14 [.04, .23] | .35 [.28, .42] | -.00 [-.10, .09] | .24 [.19, .30] |
| control: A's event from the other neutral version | -.01 [-.07, .04] | -.02 [-.03, -.00] | .01 [-.05, .08] | .00 [-.01, .02] |
| check: all entries, the sentence too | | 1.00 | | 1.00 |

- **Y5a wrong, and far off** (.45 and .25 predicted). **Y5b wrong** (.7 and .45 predicted). Y5c right. Y5d wrong. Y5e right: facts of A right 89 % with and without; other person .41 points, control .44.
- The rule's first case holds on 7B (the upper end .10 is well under 1/3): **Experiment 3, learnt from pairs in which the feeling is stated, is closed.** The true entries of the event hold next to nothing of a feeling stated one sentence earlier, so a map that copied them perfectly would do nothing.
- **What this does NOT show: that no edit of these entries can work.** The wording of the rule in section 8 ("no map on these entries can do what even the true entries cannot") claims too much. P8 already moved the writing of 7B by .75 [.46, 1.04] points there, with a direction made from good and bad OUTCOMES, on other texts. So the natural counterfactual is not an upper bound for an edit at a given place. It is only the limit of an edit that imitates it.
- The reading that fits Y1, Y4 and Y5 together: a statement is kept where it was made, and is looked up there. The entries behind it do not take it over, above all when they bring evidence of their own. Here the event goes on implying the old feeling, and the model works that out anew each time.
- Even the sentence is not lossless: with it the facts of A are right in 70 % of the texts on 7B, against 89 %. Part of the cost of moving an implied feeling lies in the contradiction, not in the method.
