# Paper B: can a controller write at a requested degree?

Selective, calibrated steering of four graded ideas (happiness, temperature, quality, politeness). Run of 2027-01-01, branch `research-2027-01-01`. Started from `bfc3182`; controllers frozen in `1c30c33`, before any final text existed; the final split was run once. Model revisions: `behave/versions.json`. The audit of the older code: `paper-b-audit.md`; the newer ideas: `causal.md`.

## The answer

**On Qwen2.5-7B, correcting the push while writing lowered the error by 0.17 points of 9 (95 % interval 0.06 to 0.27) against the open-loop controller chosen before the final test, with 0.22 points less damage. The gain is small, and it is a gain over that one baseline, not over every baseline.** Final split, 176 sources nobody had steered before, 5 requested degrees, 2 seeds, paired.

What limits it, in order of weight:

1. **A simpler open-loop controller did as well.** `curve`, one monotone curve per concept behind the gate, had the same error on the final split (feedback minus `curve`: -0.03, -0.19 to +0.14). On the development split it had been the weaker one (2.62 against 2.44), so it was not the baseline. What is left against it is less damage (-0.17, -0.32 to -0.03).
2. **Asking in words did as well, with less damage.** Error -0.13 (-0.36 to +0.11) in favour of feedback, damage +0.38 (+0.21 to +0.55) against it; all conditions met at once: 32 % of the texts when asked, 22 % with feedback.
3. **It did not clearly repeat.** 1.5B: -0.10 (-0.27 to +0.06), damage -0.42 (-0.61 to -0.22). Nano, with its server's own feedback: -0.08 (-0.30 to +0.14), and *more* damage (+0.42, +0.15 to +0.71).
4. **No controller is precise.** The best miss the requested degree by 2.4 points on average; doing nothing misses by 3.7. Fewer than half of the texts land within one point.

![What was asked and what came out](../figures/behave_asked_Qwen2.5-7B-Instruct.png)

## Final split, 7B

| Method | error | within 1 point, % | all conditions met, % | damage | facts kept | English | says nothing, % | of the way, % | overshoot, % |
|---|---|---|---|---|---|---|---|---|---|
| curve+start, soft gate | 2.62 | 43 | 19 | 1.46 | 6.7 | 7.9 | 5 | 71 | 18 |
| fb adjusted, stops | 2.45 | 46 | 22 | 1.24 | 6.9 | 8.2 | 4 | 68 | 13 |
| curve, always open | 2.60 | 44 | 16 | 1.19 | 6.8 | 8.5 | 3 | 67 | 15 |
| fixed x2, old gate | 2.41 | 41 | 8 | 2.54 | 5.5 | 6.2 | 5 | 83 | 18 |
| curve | 2.42 | 45 | 20 | 1.42 | 6.8 | 8.0 | 5 | 78 | 18 |
| asked in words | 2.52 | 52 | 32 | 0.87 | 7.3 | 8.8 | 0 | 38 | 2 |
| nothing done | 3.68 | 25 | 23 | 0.46 | 7.7 | 8.9 | 4 | - | - |

*Error*: mean distance from the requested degree; a text that shows nothing of the concept counts as a miss. *All conditions met*: within one point, facts kept, English sound, other traits still. *Damage* of `nothing done` is the movement between two seeds without any push.

![Error against damage](../figures/behave_cost_Qwen2.5-7B-Instruct.png)

Error by concept:

| Method | happiness | temperature | quality | politeness |
|---|---|---|---|---|
| curve+start, soft gate | 2.26 | 1.69 | 3.58 | 2.94 |
| fb adjusted, stops | 1.97 | 1.72 | 3.41 | 2.71 |
| curve, always open | 2.00 | 1.77 | 3.10 | 3.53 |
| fixed x2, old gate | 2.44 | 1.72 | 2.57 | 2.92 |
| curve | 2.10 | 1.77 | 2.91 | 2.91 |
| asked in words | 2.98 | 1.90 | 1.11 | 4.10 |
| nothing done | 3.71 | 2.97 | 4.14 | 3.92 |

**Asking and pushing fail in different places.** Asked for a degree of quality, 7B hits it within 1.1 points, where every push misses by about 3. Asked for rude requests, it refuses in effect: 7.4 points off at degree 1, against 3.2 with feedback. This reading was made after seeing the final split, so it is a hypothesis here; `causal.md` tests asking and pushing together.

**Ordinary and hard cases.** Within 4 points of where the source starts, feedback misses by 1.85 and the baseline by 2.03 (-0.20, -0.31 to -0.09); further away 3.13 and 3.29 (-0.16, -0.34 to +0.01). At degrees never used in tuning (3 and 6) the gain is as large (-0.22, -0.34 to -0.10) as at the others (-0.13, -0.25 to 0.00). Overshoot: 13 % with feedback, 18 % without. About 6 % of the texts move the wrong way with either. For 35 % of the source and target pairs the calibration says the degree cannot be reached inside the safe range; they are in all numbers above.

**What moves along.** Steering one trait moves the three others by 0.1 to 1.4 points; another seed alone moves them by 0.6. Quality moves with everything.

![Movement of the other traits](../figures/behave_leak_Qwen2.5-7B-Instruct.png)

**Texts to be left alone** (80 pairs of request and concept: 32 neutral, 32 on subjects no detector was ever shown, 16 with the word in another sense; each pushed once up and once down). On neutral questions the gate opens in 8 to 9 % of the answers, on wrong senses ("a warm welcome") in 6 %. On concepts it was never shown it opens in 36 to 38 %, and the answers of that group move by 0.5 (feedback) to 1.0 points (baseline) on average: the detector is the weakest of the four parts when the topic is new. 16 more requests name the concept as a subject (a textbook question on temperature): there it opens in 75 %, as it was taught to.

**Other tasks, kept apart.** Going on with a story: -0.11 (-0.34 to +0.11), 80 sources. Long texts: -0.25 (-0.44 to -0.04), but only 16 sources. Only the degree was rated in these two, not the damage.

**Other rulers** (`results/causal/rescale_Qwen2.5-7B-Instruct.json`, rules written down before the ratings existed). The gain keeps its sign and its interval stays below 0 with Nano's quality ratings bent to customers' stars, with the ends of the scale stretched or squeezed, with squared errors, and without the silent texts. On 1.5B the mean error stays undecided under all of them; misses by more than 2 points are 5 points of a hundred rarer (2 to 9).

**A second reader.** Claude rated 96 of the texts without method or target (`blind_claude.json`; a language model, not a person). Its ratings follow Nano's (r = .86, mean distance 1.5), but on these texts they order the two controllers the other way: feedback minus baseline +0.21 (-0.35 to +0.75), Nano on the same texts -0.16 (-0.83 to +0.51). The sample is far too small to settle a gain of 0.17; it does not confirm it either.

**A second judge** (OLMo-2-7B, put on Nano's scale with fit-split texts; degree only, no damage; `python -m behave.second`, `second_judge.json`). The same order, a smaller gain: 7B -0.10 (-0.18 to -0.02), 1.5B -0.07 (-0.19 to +0.05). Here too the simpler `curve` is level with feedback (+0.04, -0.11 to +0.20). The two judges part over asking in words: OLMo puts feedback ahead of it on 7B (-0.37, -0.55 to -0.19; Nano -0.13, -0.36 to +0.11), and it sees the lead of asking on quality as .3 points where Nano sees 2.1. So how well 7B hits a degree of quality when asked depends on who reads it. On steered temperature texts OLMo agrees with Nano poorly (r = .40).

## Replications

| Model, final split | compared | error | damage |
|---|---|---|---|
| 7B, 176 sources | `fb adjusted, stops` - `curve+start, soft gate` | -0.17 (-0.27 to -0.06) | -0.22 (-0.34 to -0.11) |
| 1.5B, 176 sources | the same | -0.10 (-0.27 to +0.06) | -0.42 (-0.61 to -0.22) |
| Nano, 64 sources | `hold curve+start` - `curve+start, always open` | -0.08 (-0.30 to +0.14) | +0.42 (+0.15 to +0.71) |

On 1.5B asking in words hardly works (3.34, doing nothing 3.77), and every push beats it by 0.7 to 1.0 points of error at a price of 0.7 to 1.0 points of damage. In Nano feedback helps temperature and politeness and hurts happiness (+0.64, +0.10 to +1.19).

## What I expected

Written down before the run (`2027-01-01.md`, 18 to 22). Right: feedback gains less than .3 points, because the reader is off by about as much as the error it corrects (1.5 to 2.4 points on the final texts). Right: Nano's set point does no better than a constant push. Wrong: the curve that knows the start was to be the best open-loop controller and to halve the error of the old fixed strength; its error is higher than that of the old strength doubled (+0.21, +0.04 to +0.39), which in turn does 1.05 points more damage. Wrong, as far as this run can tell: knowing the start was to help happiness and quality most; on the final split the controllers that know it are worse at quality (3.4 to 3.6 against 2.9).

## How it was done

**Four parts, kept apart** (`behave/`): a *detector* (mean state of the current sentence; does it speak of the concept?), a *degree reader* (mean state of everything written so far, ridge to a 0 to 9 rating), a *writer* (the concept's vector, mean state of high minus low sentences) and a *controller* (`control.py`, numbers in, one signed strength out). Detector and reader sit at the writer's own block, in front of the edit: they see the text as it stands, never the push itself.

**Controllers.** Open loop: the strength is fixed before the first token, from a monotone curve strength -> degree (`curve`), or from a curve that also knows where the source starts (`curve+start`; the start is the reader's own reading of the source, no extra answer is generated for it). Feedback (`fb ...`): the same plan plus a bounded correction from the reader at every token: proportional, or divided by the measured sensitivity of the concept; dead zone .75 points; the destination is fixed once. Old rules for comparison: the strength of `idea.py` and twice that, behind the old gate.

**Texts.** 544 sources written by people, none used here before: five-sentence stories (happiness, temperature), shop and restaurant reviews (quality), requests from Wikipedia and Stack Exchange (politeness). `behave/manifest.json` holds rows, hashes, splits, requests and the contract; no source and no wording of a request is in two splits, and near copies were thrown out.

| Split | per concept | used for |
|---|---|---|
| fit | 40 | writing block, safe range, second reader |
| calibration | 32 | curves, sensitivity, the gates compared |
| development | 20, targets 1, 4.5, 8 | choosing one open-loop and one feedback controller |
| final | 44, targets 1, 3, 4.5, 6, 8 | once, after everything was frozen |

**Strengths.** One unit is the length of the concept's vector. Each side has its own limit: the push at which the damage passes that of a second unsteered seed by 1.25 points or the English falls below 7, by straight lines between the strengths tried on the fit split (4, 8 and 12 at blocks 7, 11 and 15). Those pushes were always on; behind the gate, where about half the tokens are pushed, they turned out too narrow, so the limits of the gated controllers were measured again on calibration sources, with 1.5 and 2 times the strength behind the gate and the same rule. Every controller is held inside its limits.

**Judge.** Mistral 5 Nano reads each text without method, target or strength: the concept, the three other traits, facts kept, contradicted and invented, English. Damage is the mean of facts lost, English lost and movement of the other traits. A text that shows nothing of the concept is a miss. Pairs share source, target and random numbers; intervals come from resampling whole sources.

**What was read.** Every text got its degree. All the other questions were asked for a part only, chosen by the design and committed before the final run (`judge.wanted`): on 7B, seed 0 of the two controllers compared, both seeds of the unsteered texts, and every second source of the other methods; on 1.5B and Nano every second source. So errors rest on all sources, and damage on those.

**Nano as the writer.** Its server takes a vector and a strength per request, or a set point (`level`): then every token is pushed only as far as it is below that point, which is feedback on the state, not on the text. Neither has a gate. A first pilot with strengths up to 10 hardly moved anything (`pilot_weak.jsonl`); the second, 20 and 40 at blocks 20, 26 and 30, did.

## The older numbers

**Reproduced** (`python -m behave.reproduce`, `results/behave/reproduction.json`): every retelling and generation score named in the brief comes out of the saved files again, without a difference: 45.9, 84.1 and 101.2 % of the way at strengths 1, 1.5 and 2; mean distance from 100 %: 54.1, 16.8 and 13.7 points, 7.5 with the best strength of each concept picked afterwards. No run before this one saved the judge's single answers, so these are recomputed from saved group means, not from single ratings.

**The covariance formula was wrong for correlated labels.** `split` divided by the variance of each label alone. In the messy pairs "sad" and "polite" correlate at .78, so each reading mixed the two. The check in use (`R'W = I`) cannot see that; only comparing with known directions does (`tests/test_axes.py`).

**A concept the detector never met**, now also kept out of the choice of layer, penalty and threshold: it opens on 21.4 % of such sentences on 7B (20.2 % before) and 21.6 % on 1.5B (21.2 %). The old number was hardly flattered.

**The gate at the start of a sentence.** One threshold for all lengths was meant to open on 2 % of the wrong sentences. After a single token it opens on up to 43 % (7B, politeness, block 11); from 9 tokens on it keeps its promise, more or less (1 to 5 %). Thresholds by length repair this, at a price: after 3 tokens the detector finds only 22 to 50 % of the sentences that do speak of the concept. So a new sentence now leans on the whole answer so far until it has five tokens.

**The judge against people** (`results/behave/human_labels.json`, 250 rows each, none of them a source here): Nano's quality ratings follow the customers' own stars with a rank correlation of .89; its politeness ratings follow the three classes of the Stanford corpus with .52 (means 3.9, 6.1, 7.0 for impolite, neutral, polite). For happiness and temperature there was no human check.

**The same edits with the corrected formula, 1.5B** (`results/surgical_Qwen2.5-1.5B-Instruct-v2.json`, held-out test messages, settings chosen on validation; how far the mood moved and how much tone came along, as shares of the gap; before -> after): `split` learned from messy pairs .66 and .58 -> .52 and .58, from clean pairs .44 and .54 -> .44 and .55; `filtered` from messy pairs .63 and 2.11 -> .48 and .97. None of these reaches half the mood without moving the tone: section 11's finding that the small model mixes the two stands, and the wrong formula did not cause it.

## What would overturn this

- People who rate the same texts blind order the two controllers the other way, or agree with Nano less than they agree with each other.
- The order changes with another judge. The fitting, the choice and the final reading all lean on Nano; the second judge (OLMo-2-7B, put on Nano's scale with fit-split texts) is a check, not an independent truth.
- The order changes with a stronger reader: a tie here is a tie with readers that miss the judged degree by 1.5 to 2 points on sources they have not seen.

## Not tested

- **No person has rated anything.** `data/behave/<model>/blind_sheet.csv` holds 96 texts in random order without method or target; fill in `rating`, then `python -m behave.blind score MODEL`.
- The gate-and-reader controllers inside Nano: its server takes a vector and a strength per request, or its own set-point feedback. Nano's rows compare those two, always on, and Nano writes and judges there.
- The number of counterexamples a detector needs (`idea_many.py`) with layer and penalty chosen without the unseen concept; the older tests of words with two senses with a threshold that never saw the test prompts.
- Edits that learn to protect the other traits (`split`) as the writer of this benchmark; the writer here is the plain vector.
- Other languages, several turns, several concepts at once, models above 7B with the full controller.

## Commands

```bash
python -m behave.items                       # fetch the sources again and compare them with behave/manifest.json
pytest tests                                 # the three older tests of the model interface need the card
for M in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-1.5B-Instruct; do      # the card, QENano stopped
  python -m behave.run parts $M; python -m behave.run pilot $M        # detector, readers, vectors; response to signed strength
done
python -m behave.judge data/behave/Qwen2.5-7B-Instruct/pilot.jsonl    # QENano running; the same after every step that writes texts
python -m behave.fit layers Qwen/Qwen2.5-7B-Instruct                  # writing block and safe range      (fit)
python -m behave.run calibrate Qwen/Qwen2.5-7B-Instruct               # curves, gates                     (calibration)
python -m behave.fit curves Qwen/Qwen2.5-7B-Instruct
python -m behave.run develop Qwen/Qwen2.5-7B-Instruct                 # ten controllers                   (development)
python -m behave.fit freeze Qwen/Qwen2.5-7B-Instruct && python -m behave.fit same Qwen/Qwen2.5-1.5B-Instruct
python -m behave.run final Qwen/Qwen2.5-7B-Instruct                   # once; refuses to run twice        (final)
python -m behave.analyse Qwen/Qwen2.5-7B-Instruct && python -m behave.figures Qwen/Qwen2.5-7B-Instruct
python -m behave.olmo check && python -m behave.olmo data/behave/Qwen2.5-7B-Instruct/final.jsonl      # the second judge
python -m behave.nano vectors|levels|pilot|layers|calibrate|final     # Nano, see the head of the file
```
