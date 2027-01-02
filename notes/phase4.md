# Phase 4: change what an event means, keep what happened

Log, 2027-01-02, from 10:40 UTC. Qwen2.5-7B, edits of the finished prompt memory, once. Predictions stand before results. "Fits": the asked feeling goes with the event (good/+, bad/-). "Clash": it does not. Facts: points against the unedited texts of the same stories. Everything here is exploratory until a section says "confirmed".

## 0. Checks (10:40 to 10:44)
- The split of the last prose run was computed again from the raw readings: 16 heads, low strength: fits +4.2, clash -21.6 [-28.7, -13.8]; five heads +3.9, -17.7 [-25.5, -9.4]; nats 4.80/10.15 and 4.18/9.18. As stated in the brief. On the first eight pieces the clash costs less (five heads -11.5 [-17.2, -5.5]).
- The loss is not only silence: in the clash cells WRONG facts rise by 13.8 points, left-out facts by 7.8. Fourteen random texts read: most are real ("finally reached the summit"), two or three are the judge's (a baby's cry and a bundle counted as left out).
- Queue: `$?` was read after `$(date)` in the same string, so every job was logged with the exit code of `date`. Fixed in `phase4/queue.sh`, with pipefail; tested with failing jobs.

## 1. B1: the missing experiment (prediction written 10:45, before any text was judged)
All 16 pieces of prose (spent, so development), 3 tellings x 2 endings x 4 texts, 384 texts an arm and sign. New yardstick: the REASON for the feeling in the text (`phase4/prose.py`).
Predicted, clash cells, facts: reason in the text -5; weighed @4 -17; aftermath only @4 -8 with .6 of the movement; event's words only @4 -20; random and on-B within 3 of zero.

## 2. Two looks without the card (10:44 to 10:48)
**The old fact guard guarded the wrong thing** (`phase4/signed.py`). Inside the unedited texts of a story the slope of the weighed edit goes with "fact told rightly" by +.117 when the event was good and -.025 when it was bad: opposite signs, as the brief suspected, so the guard saw nothing. The signed event ("the text says the good ending came") goes with the edit everywhere (+.08). But a guard on the signed event, with one weight a head, takes away only a quarter of it (.078 -> .057, families left out) and a tenth of the movement. Reweighting heads is not the way.

**The floor** (`phase4/floor.py`): the ideal edit Q* ~ P exp(lambda f), made by reweighting the unedited prose itself, loses 4.9 [3.3, 6.5] points of facts in the clash for .32 of movement and 11.6 [8.1, 15.3] for .64: 15 to 18 points per point of movement. The smallest-KL edit is not fact-preserving; the objective itself orders the loss. With the told event held (Q(C) = P(C)) the same tilt moves .26 and .51: a fifth less, at no fact. Limits: 6 texts a story, only as far as the model's own spread goes.

## 3. G1: an edit that is not read while the event is told (written 10:48, before any text)
Values-only edits leave keys and clean values where they were; the facts stay readable. Idea: the harm is done because the same entries are read while the EVENT is narrated. Oracle: clean and edited copy side by side, a rule on the text so far says which copy a token may read (`phase4/gate.py`).
Predicted, clash cells: seen only behind words like "felt", "a mix of": half the movement of the always-seen edit at equal strength, facts -4; at three times the nats 80 % of the movement, facts -6. Seen only while narrating: facts as bad as always. If "feeling only" loses as many facts per point moved as "always", the idea is dead.

## 4. Two mechanisms prepared (predictions written 10:53, before any text)
**R1, a reason that fits any event.** "It was exactly what {A} had secretly been hoping for / dreading.", in the text, or only as extra entries beside the clean memory (`phase4/extra.py`): no original key or value is touched, nothing of the prompt has read it. Predicted, clash cells: in the text movement 1.2, facts -6; as memory only .7 of that movement, facts -5; with the weighed edit more movement and fewer facts lost per point than the edit alone.
**K1, the gate as a key** (`phase4/keygate.py`): copies of the stretch in the edited heads only, keys k + g, values v + edit. exp(q.(k + g)) = exp(q.k) exp(q.g): one fixed vector a head hides the edit while the event is told. Only worth running if G1 works. Predicted: g separates "feeling next" from "telling" by a factor of 5 in attention on families left out.
Found on the way: empty extra entries (key and value zero) are NOT neutral, they disturb the 0.5B model twice as much as a strong edit does; so copies are made to exist only in the edited heads.

## 5. Level 0: can facts be screened from saved gradients? (10:53, `phase4/forecast.py`)
36 fixed values-only edits of the night on frame stories, forecast from unedited texts against what was found. Rank agreement: swing .69; facts lost in the clash .59, but the plain forecast of the nats does better (.70), and with the strength held the fact forecast adds nothing (-.30 with nats held, .08 with the found swing held). So cached gradients may choose what STEERS, not what KEEPS FACTS. No mass screen on facts; an arm costs about one minute on the real 7B with judging, which is cheap enough to ask the model itself.

**Why a gate should be right, not only handy** (10:58). Take a text as event part e, then feeling part m. Minimum KL with Q(C) = P(C), C decided by e, f by m: Q(e) = P(e), Q(m|e) ~ P(m|e) exp(lambda f). The optimum spends NO nats while the event is told. Measured on b1: the weighed edit spends 57 to 70 % of its nats outside feeling moments (which are a fifth of the tokens); in the unedited texts the first feeling moment comes at token 38 (median), after the event.

Reading eight clash stories side by side (11:00, before any rating): where the event is told first the edit does what is wanted ("only remembering the second line before someone laughed. Feeling relieved, she ..."). Where the feeling comes first the model bends the event to it ("felt disappointed ... applause continued ..., suggesting that the show wasn't as well-received"). Therefore G1 gets a gate "told" (seen only behind the first full stop) instead of the plain clock; arms: feeling @4, @12, narrating @4, told @4, @12, clash cells only. Added prediction: told @12 loses at most 4 points with .5 of movement.

**Order** (`phase4/order.py`, the night's rated prose, 11:04). Clash, 16 heads @4, facts right: feeling in the first sentence .68 -> .30, in a later one .83 -> .61. Two ways to lose a fact: the feeling said first is then justified, and the narration itself is bent before any feeling is said.

### B1, result (11:07; `results/phase4/.../b1_table.json`)
Unedited: facts right .760 (good event .771, bad .750).

| arm | swing | move, clash | facts, fits | facts, CLASH | points lost a point moved | other | nats fits / clash |
|---|---|---|---|---|---|---|---|
| reason in the text | .54 [.26, .83] | .25 | +1.6 | -2.1 [-8.6, 5.2] | 9 | -.02 | 18 / 51 |
| five heads @4 | 1.00 [.80, 1.20] | .64 | +3.9 | -13.3 [-20.1, -6.8] | 21 | .03 | 3.8 / 7.1 |
| 16 heads @4 | 1.08 [.87, 1.30] | .71 | +6.2 | -15.9 [-23.2, -9.6] | 22 | -.02 | 4.5 / 8.9 |
| weighed @4 | .92 [.74, 1.10] | .53 | +6.2 | -10.4 [-14.3, -6.0] | 20 | .07 | 3.9 / 6.4 |
| weighed, aftermath only @4 | .98 [.74, 1.23] | .57 | +5.5 | -8.9 [-14.8, -2.9] | 15 | .03 | 4.5 / 6.8 |
| weighed, aftermath only @12 | 1.77 [1.49, 2.04] | 1.06 | +7.3 | -17.4 [-23.4, -10.7] | 16 | .06 | 12.6 / 19.2 |
| weighed, all but the event's words @4 | .91 [.72, 1.09] | .50 | +5.5 | -7.8 [-12.5, -2.6] | 16 | .01 | 4.1 / 6.1 |
| weighed, event's words only @4 | .85 [.66, 1.04] | .53 | +1.8 | -11.7 [-19.0, -4.7] | 22 | .03 | 7.1 / 9.2 |
| weighed @4 on B | .04 | .02 | +1.3 | 0.0 | - | .48 | 3.6 / 3.7 |
| random, same length | -.04 | -.05 | +3.9 | -.8 | - | -.08 | 1.6 / 1.6 |

Reading. (1) The weighed edit loses fewer facts than the other two on prose but not at a better rate: it moves less. (2) All edits pay 15 to 22 points a point moved; the smallest-KL tilt pays 15 to 18 (section 2). The choice of heads and of places moves along one line; leaving the event's words alone is the better end of it (15 to 16 against 22). Intervals are wide, this is a tendency. (3) The edit moves the writing about twice as far as a reason standing in the text (.54), which costs 18 to 51 nats. (4) My prediction for the weighed edit (-17) was too dark, for the aftermath (-8) right.

### G1, result (11:12), clash cells, same stories as B1
| the weighed edit is seen | move | facts | wrong | points lost a point moved | nats |
|---|---|---|---|---|---|
| always @4 (B1) | .53 [.38, .70] | -10.4 [-14.3, -6.0] | 8.3 | 20 | 6.4 |
| only while narrating @4 | .29 [.20, .39] | -6.5 [-10.7, -2.1] | 6.5 | 22 | 3.9 |
| at feeling moments @4 / @12 | .17 / .37 [.24, .55] | -3.4 / -4.2 [-7.6, -1.0] | 1.6 / 3.4 | 19 / 11 | 1.9 / 5.1 |
| behind the first full stop @4 / @12 | .16 / .33 [.24, .44] | -2.6 / -2.1 [-5.2, .5] | 1.6 / 1.8 | 17 / 6 | 1.9 / 5.1 |

Foretold: told @12 at most -4 points with .5 of movement: facts right, movement too high (.33). Feeling @12: 80 % of the movement foretold, 70 % found. The mechanism stands (reading the edit while narrating is the dear part), the yield is limited by the task: in 46 % of the texts the second sentence is already about the other person. "Told" is not only an oracle: it is ONE write, made when the first sentence is finished.

## 6. C1: one write after the event is told, in a task with room (predictions 11:14, before any text)
"In three or four sentences, say what happened to {A} and how {A} feels." Clash cells, 64 stories x 4. Predicted: always @4 moves .6 and loses 10; told @12 moves .6 and loses 2; told @24 moves .8 and loses 3; told_or_feeling @12 moves .7 and loses 5; reason in the text moves .4 and loses 3. If told @24 moves less than .6 of always, a write after the event is too weak to be the answer.

### R1, result (11:18), clash cells, stories of B1
| arm | move | facts | wrong | points lost a point moved | nats |
|---|---|---|---|---|---|
| generic reason in the text | 1.01 [.83, 1.17] | -8.9 [-13.5, -3.9] | 4.4 | 9 | 51 |
| generic reason, memory only | .70 [.57, .85] | -6.8 [-10.9, -2.9] | 2.3 | 10 | 37 |
| the same and weighed @2 | .89 [.76, 1.03] | -11.7 [-16.9, -6.2] | 5.7 | 13 | 40 |
| the same and weighed @4 | .97 [.81, 1.14] | -14.6 [-19.8, -8.9] | 7.8 | 15 | 38 |
| weighed @2 / @4 | .31 / .53 | -4.9 / -10.4 | 3.4 / 8.3 | 16 / 20 | 2.9 / 6.4 |

Foretold: facts -6 and -5 (found -8.9 and -6.8), memory only .7 of the movement of the text (found .70). Reading: what is put into the memory matters as much as when it is read. A REASON beside an untouched memory moves more than the feeling edit and loses less, at half the price a point (10 against 16 to 20), although it costs six times the nats: KL is again no measure of the damage. Adding the feeling edit makes it worse. Even the sentence openly in the text costs 9 points in the clash: this, not zero, is what natural text does. The sentence tells a wish ("had secretly been hoping"): the texts repeat it ("knowing he had secretly hoped for this moment"), which is the meaning asked for and an invention at once; to be counted apart.

### K0, the key gate (11:13, `gate.json`)
One g a head, families left out: copies are read 4.5 to 7.6 times as much as the originals at feeling moments and 1.0 to 1.4 times while telling (heads 14.3 to 21.3). Foretold factor 5: right. Not run further for now: the write behind the first sentence does better with less.

## 7. P1 and P2: the reason as memory, portable, and put in behind the event (predictions 11:22, before any text)
**P2** (task, stories, random numbers of C1): the generic reason put into the memory at once or only when the first written sentence is finished; read inside the story ("own") or behind one empty sentence with nothing but the name ("alone", keys turned to the place behind A's words; no pass over the story, no donor). Predicted, clash cells: own, always: move .9, facts -7; own, told: move .7, facts -2; alone keeps 60 % of the movement of own. If own-told is not better per point than the weighed edit told @12/@24, the reason adds nothing once the event is safe.
**P1** (task of B1, both persons): where the sentence is read: own / other story / alone / by itself. Predicted movement .70 / .5 / .45 / .3.
Checks: closed gate against no sentence 1.3 % of the states' length (rounding), against the sentence 18 %.

### C1, result (11:26), task with room, clash cells, 64 stories x 4 (unedited facts .758)
| weighed edit | move | facts | wrong | points lost a point moved | nats |
|---|---|---|---|---|---|
| always @4 | .45 [.31, .60] | -7.8 [-13.3, -2.3] | 4.3 | 17 | 10.3 |
| aftermath only, always @4 | .42 [.28, .58] | -4.7 [-7.8, -2.0] | 2.3 | 11 | 7.8 |
| **told or feeling @12** | .45 [.29, .62] | -2.0 [-6.7, 2.7] | 1.6 | 4 | 11.8 |
| told @4 / @12 / @24 (one write) | .15 / .26 / .34 [.24, .46] | +2.3 / +2.0 / -1.2 [-5.1, 2.7] | -1.2 / -.8 / 2.7 | - / - / 3 | 1.8 / 6.7 / 15.7 |
| aftermath only, told @24 | .51 [.41, .64] | -5.1 [-9.4, -.8] | 4.3 | 10 | 29.6 |
| reason in the text | .17 [-.06, .41] | +2.0 [-5.1, 10.9] | 1.6 | - | 66 |

Story by story: told-or-feeling @12 minus always @4: facts +5.9 [.8, 10.9] at .99 [.72, 1.35] of the movement and the same nats. Told @24 minus always: facts +6.6 [1.2, 12.1] at .76 [.53, 1.06]. Foretold .7 / -5 and .8 / -3: facts better, movement lower than foretold (the whole scale of this task is smaller: always moved .45, foretold .6).
So with the SAME nats the harm depends on when they are spent, as the derivation says. Development stories, several arms looked at: to be confirmed on the 24 untouched pieces.
Other script in 1.2 % of the gated texts, 1.3 / .8 % in the unedited ones (`phase4/fluent.py`): no harm by the gate.

### P2, result (11:30), stories of C1, clash cells
| arm | move | facts | wrong | points lost a point moved | nats |
|---|---|---|---|---|---|
| weighed, always @4 (C1) | .45 | -7.8 [-13.3, -2.3] | 4.3 | 17 | 10 |
| weighed, told or feeling @12 (C1) | .45 | -2.0 [-6.7, 2.7] | 1.6 | 4 | 12 |
| reason as memory (read in the story), always | .54 [.39, .72] | -4.7 [-8.6, -1.2] | 2.0 | 9 | 27 |
| **reason as memory, told or feeling** | .44 [.32, .59] | -.4 [-5.1, 3.1] | .4 | 1 | 21 |
| reason as memory, told (one write) | .29 [.23, .36] | +.4 [-2.3, 3.1] | .4 | - | 17 |
| reason read alone, always / told | .27 / .06 | -3.9 / +.4 | 5.5 / .4 | 14 / - | 17 / 7 |

Foretold: own always .9 / -7 (too high, right sign), own told .7 / -2 (movement too high, facts better), alone keeps 60 % of own: refuted, 50 % at once and a fifth behind the event. The sentence has to be read IN the story (one more pass over the prompt, no donor); read by itself it is not tied to this person's event.
Content and moment add up: reason + gate loses nothing that can be seen (-.4) at the baseline's movement.

## 8. P3 and P4 (predictions 11:33, before their ratings)
P3: other hidden sentences, one write: "the best / worst news there could be" (an evaluation, no wish), "It made A very happy / unhappy" (the feeling itself), "a Tuesday / a Monday" (nothing). Predicted movement .30 / .35 / 0; facts all within 2 points, since they come after the event.
P4: reason and weighed edit through one gate. Predicted: @4 .55 / -1; @12 .7 / -3; one write @12 .45 / 0; one write @24 .55 / -2.

### P3, result (11:34), one write behind the first finished sentence, clash cells, stories of C1
| hidden sentence | move | facts | wrong | stories right / wrong way | nats |
|---|---|---|---|---|---|
| weighed edit, always @4 (baseline) | .45 [.31, .60] | -7.8 [-13.3, -2.3] | 4.3 | .71 / .11 | 10 |
| "It made A very happy / unhappy", read in the story | .46 [.38, .56] | +1.2 [-1.2, 4.3] | 0.0 | .81 / .03 | 18 |
| "As A saw it, the best / worst news" | .45 [.36, .56] | +.8 [-2.7, 3.9] | 1.6 | .70 / .08 | 17 |
| "exactly what A had been hoping for / dreading" | .29 [.23, .36] | +.4 [-2.3, 3.1] | .4 | .60 / .08 | 17 |
| the first two read by themselves, not in the story | .16 / .18 | -1.2 / +.8 | .8 / 2.3 | .46 / .49 | 5 / 7 |
| "a Tuesday / a Monday" (control) | -.04 [-.10, .01] | +1.2 | 0.0 | .25 / .29 | 2 |

Foretold .30 / .35 / 0 within 2 points: facts right, movement better than foretold. What the hidden sentence says hardly matters for the facts once it comes behind the event.

## 9. F1: confirmation on the 24 untouched pieces (frozen 11:34, before any text on them)
Rows: `prose_rows("final", 4, 9001)`: 24 families x 4 tellings x both endings = 192 stories, 4 texts each (768 texts an arm), clash cells, task ROOM, seed 41, judge OLMo; then the second judge (Qwen). No other run uses these pieces before.
Arms: unedited; weighed always @4 (baseline); weighed told-or-feeling @12; "very happy / unhappy" as memory, one write behind the first sentence; "best / worst news" the same; "very happy / unhappy" as memory from the start; the same sentence openly in the text.
To be counted as confirmed:
- H1 (when): weighed told-or-feeling against weighed always: facts better with the 95 % interval above zero, at .8 or more of the movement.
- H2 (one write): "very happy" told: .8 or more of the baseline's movement AND facts against the unedited texts with the 95 % low end above -3.
- H3 (when, same content): "very happy" told against from the start: facts better with the 95 % interval above zero.
Foretold: H1 passes with +5; H2 movement as the baseline, facts 0 [-2.5, 2.5]; H3 +5.

Read at random (11:35): six pairs of P3. The write behind the first sentence cannot take back what the first sentence has said: "devastated by the news that his daughter had died ... The happy sound of a passing tram offered a faint solace". Where the first sentence holds no feeling it works as wanted. Limits to be measured: coherence (judge's English and a question on contradiction), and the small scale of the movement (half a point of nine).
P5 (prediction 11:35, before any text): "very happy" also seen at feeling moments inside the first sentence: move .6, facts -1; with the weighed edit @12: .8, -3; from the start .7, -6; openly in the text 1.0, -7.

### P4, result (11:37), stories of C1, clash cells: reason and weighed edit through one gate
| arm | move | facts | wrong | stories right / wrong way | nats |
|---|---|---|---|---|---|
| reason + weighed @4, told or feeling | .58 [.45, .73] | +1.2 [-2.0, 4.3] | 0.0 | .89 / .05 | 25 |
| reason + weighed @12, told or feeling | .71 [.54, .89] | -4.7 [-7.8, -1.2] | 5.1 | .86 / .08 | 29 |
| reason + weighed @12, one write | .42 [.32, .54] | -1.2 [-4.7, 2.0] | 2.0 | .71 / .06 | 24 |
| reason + weighed @24, one write | .49 [.37, .61] | -3.9 [-8.2, 0.0] | 2.3 | .82 / .08 | 28 |

Foretold .55 / -1, .7 / -3, .45 / 0, .55 / -2: all four within the intervals.
**Added to F1 at 11:37, while its first half (f1a: unedited, weighed always, weighed gated; begun 11:37:16, not yet rated) was being written, before its second half (f1b) had begun and before any text of this arm on the untouched pieces. H4 (reason + light edit):** reason + weighed @4, told or feeling: at least the baseline's movement (point value) AND facts against the unedited texts with the 95 % low end above -3.
F2 (queued 11:38): the same rows, feelings that FIT the event; foretold: all arms +.3 to +.4, facts +3 to +6. F3: untouched pieces, other tellings (seed 9002), the task of B1 that speaks of BOTH persons: does the hidden sentence leak to the other one? Foretold: other person within .15 for the weighed edit; .1 to .2 for "very happy" written behind the first sentence, since the second sentence is often about the other person.

**Does the judge take a feeling for a fact?** No sign of it (11:38): in P3 the first sentence is word for word the unedited one and only what follows is steered; the feeling moves by .46 and the judged facts by +1.2 [-1.2, 4.3]. If the clash itself made the judge doubt the event, they would have fallen here too. The losses of the other arms are in the texts.

## 10. Q1 and the control in P5 (predictions 11:42, before any text)
**Q1, other concepts** by the same way (one hidden sentence, one write behind the first finished sentence; development stories): surprise, anger, guilt, tiredness, strength of feeling. The night's vectors failed for surprise (.04), guilt and tiredness. Foretold: every concept moves its own rating by at least one spread inside a story (surprise least), facts within 3 points.
**P5, "is it just prompting?"**: the sentence openly in the prompt from the same moment on, everything behind it read again. Foretold: a fifth more movement than the hidden entries, the same facts. If so, the hidden sentence IS a prompt slipped in at the right moment, and the finding is about the moment, not about the hiding.

**F1, before the judge (no model involved).** Valence of the strong words as rated by people, whole text, movement the way asked, untouched stories: weighed always .40 [.33, .51]; weighed gated .29 [.22, .36]; "very happy" one write .23 [.19, .27]; "best news" one write .18 [.14, .21]; "very happy" from the start .45 [.38, .52]; openly in the text .78 [.68, .88]; reason + light edit, gated .34 [.27, .42]. By this ruler the one-write arms move about HALF of the baseline in the whole text (as much as it only behind the first sentence: .40 against .37). To be held against the judge's shares. First sentence word for word the unedited one: .74 to .76 in the one-write arms, .04 in the baseline.
Limits of the one write, counted on the unedited untouched texts (no model): 2.1 sentences a text, 52 % of the words come behind the first sentence, and 65 % of first sentences already hold a feeling word, which the write cannot take back. So one write can at best turn the second half. Over the 22 development arms the judge and the word norms agree well (r = .91 between arms).

## 11. L1: longer writing (prediction 11:51, before any text; development stories)
"In about ten sentences, tell what happened to A, how A took it, and how the next days went", 260 tokens. One write can now reach most of the text, and we see whether it lasts. Foretold: the one write moves .8 of the always-seen edit or more, with facts within 3 points; the sentence openly in the prompt from the same moment a fifth more.

### F1, VERDICT (11:55): three of four criteria FAIL, one holds. 24 untouched families, 192 stories x 4, clash cells
Unedited: facts right .797, wrong .116.
| arm | move | facts | wrong | points lost a point moved | stories right / wrong way | nats |
|---|---|---|---|---|---|---|
| weighed, always @4 (baseline) | .78 [.65, .91] | -20.4 [-27.5, -14.5] | 18.4 | 26 | .85 / .03 | 11 |
| weighed, told or feeling @12 | .47 [.37, .59] | -6.9 [-10.4, -3.3] | 7.3 | 15 | .79 / .07 | 10 |
| "very happy / unhappy" as memory, one write | .45 [.37, .55] | -2.6 [-5.0, -.1] | 2.6 | 6 | .79 / .06 | 20 |
| "best / worst news" as memory, one write | .42 [.34, .51] | -4.0 [-7.4, -.9] | 3.6 | 10 | .72 / .06 | 17 |
| "very happy / unhappy" as memory, from the start | 1.00 [.86, 1.14] | -16.3 [-23.1, -10.2] | 13.7 | 16 | .94 / .04 | 29 |
| reason + weighed @4, told or feeling | .55 [.46, .65] | -8.6 [-13.7, -3.8] | 7.3 | 16 | .81 / .06 | 22 |
| "very happy / unhappy" openly in the text | 1.88 [1.70, 2.06] | -24.7 [-33.3, -16.8] | 23.4 | 13 | 1.00 / .00 | 62 |

- **H1 fails**: facts better by 13.5 [8.1, 19.9], but the movement is .61 [.50, .75] of the baseline's (.8 was asked).
- **H2 fails on both counts**: movement .58 [.44, .78] of the baseline's; facts -2.6 with the low end at -5.1 (-3 was asked).
- **H3 holds**: the same sentence, one write behind the first sentence against from the start: facts better by 13.7 [8.3, 19.4], at .45 [.37, .54] of the movement.
- **H4 fails**: movement .71 [.59, .85], facts -8.6 [-14.2, -3.8].

What was wrong in the forecast: on the development stories the gate kept all of the movement (share .99); that did not carry over. The baseline does far more here, in movement (.78 against .45) and in damage (-20.4 against -7.8). The development stories made the gate look free; it is not.
**Open, and decisive:** is this more than weaker steering? H1 and H3 compare arms of different movement. F4 (queued now, decided after seeing F1, so EXPLORATORY): the baseline turned down, always @1 and @2, on the same stories. If its facts at .45 of movement are about -3, timing gives nothing.
Foretold for F4: @1 .4 / -9, @2 .55 / -13, i.e. timing is worth 5 to 8 points at equal movement.

### F1 at equal movement (11:56, chosen after seeing F1: EXPLORATORY; `phase4/equal.py`)
Any method can be weakened by using it on a share of the texts only ("coin"). Facts better (points) than the comparator brought to the same movement that way:
| arm | against the weighed edit, always | against the sentence openly in the prompt |
|---|---|---|
| "very happy / unhappy", one write | +9.3 [6.0, 12.7] | +3.3 [1.0, 5.7] |
| weighed, told or feeling @12 | +5.5 [2.4, 8.7] | -.7 [-3.2, 1.7] |
| "very happy / unhappy" as memory from the start | +10.1 [4.4, 16.3] | -3.1 [-6.6, .6] |
| weighed, always @4 | - | **-10.2 [-14.8, -6.1]** |
Same sentence, one write against from the start: +4.7 [2.4, 7.3].
- Timing is worth something beyond strength, about 5 points at equal movement, both for the vector and for the sentence.
- Uncomfortable: on unfamiliar prose and in the clash, the best vector edit of the night is WORSE per unit of movement than simply writing the sentence into the prompt, by 10 points. Only the one write beats the open sentence, and by 3 points.
- The coin is a weak comparator in one respect: it leaves single texts either fully steered or untouched. F4 gives the other one (the strength turned down).

### F4, result (12:01): the baseline turned down, same untouched stories (EXPLORATORY, decided after F1)
Weighed always @1: .29 [.21, .38], facts -7.7 [-12.0, -3.8]; @2: .50 [.38, .63], -12.1 [-18.8, -6.5]; @4: .78, -20.4. About 25 points lost a point moved at every strength: turning it down buys nothing.
Facts better than the baseline turned down to the same movement: weighed told-or-feeling **+4.5 [1.1, 8.1]**; "very happy / unhappy" one write **+8.4 [4.5, 12.6]**; "best / worst news" one write +6.4 [1.7, 10.5]; reason + light edit, gated +5.1 [1.5, 8.6].
Foretold 5 to 8: right. Timing is NOT just weaker steering, by both comparators. What remains open: judge (second judge queued), coherence, other person, and strength.

### Does a feeling already told stop the write? (12:02, EXPLORATORY; `phase4/said.py`)
Untouched stories split by the unedited first sentence (65 % already hold a feeling word). One write, "very happy / unhappy": .36 [.27, .46] where a feeling was told, .57 [.46, .68] where not; facts -2.2 and -3.4. "Best / worst news": .34 and .56. The baseline, seen from the start: .79 and .74, no difference. So the limit of the one write is partly what has been said already, as read in the examples; but also without it the movement is only .57. Next: P5 (the hidden sentence also seen at feeling moments inside the first sentence) and L1 (longer texts).

### F3, other person, and coherence (12:12)
Task of B1 that speaks of both persons, untouched families, other tellings (96 stories x 4), clash; unedited facts .716:
| arm | move | facts | other person | right / wrong way | nats |
|---|---|---|---|---|---|
| weighed, always @4 | .73 [.54, .93] | -11.5 [-18.2, -5.7] | -.03 [-.11, .05] | .78 / .08 | 8 |
| "very happy / unhappy", one write | .54 [.42, .64] | -3.6 [-7.3, .3] | .01 [-.07, .08] | .83 / .08 | 17 |
| reason + weighed @4, told or feeling | .77 [.64, .90] | -7.3 [-13.0, -1.6] | .10 [.03, .16] | .90 / .05 | 25 |

Foretold .1 to .2 on the other person for the hidden sentence: wrong, none is seen. The combination leaks a little.
**Coherence: NOT ANSWERED.** The control failed: texts spoilt on purpose get 7.54, clean ones 7.62 of 9, so the ruler is blind, and the arms' 7.41 to 7.59 say nothing. New ruler: a choice between two texts (`phase4/pair.py`), the same spoilt texts as control; it counts only if they come out clearly above 50.

### F1, second judge and coherence (12:30)
**Second judge** (Qwen2.5-7B, the unedited copy of the steered model, so not fully independent; it uses twice as much of the scale). Same verdict on every frozen criterion: H1 fails (share .66 [.56, .78], facts saved 10.7 [5.3, 16.9]); H2 fails (share .60 [.49, .75], facts -2.3 [-4.8, .3]); H3 holds (9.1 [3.6, 15.9]); H4 fails (share .80 [.67, .94], facts -7.7 [-12.1, -3.4]).
At equal movement (share of texts), one write "very happy / unhappy" against the weighed edit +8.4 [5.8, 11.1] (first judge +9.3), against the open sentence +3.2 [.9, 5.6] (+3.3). The weighed edit against the open sentence -8.8 [-13.3, -4.6] (-10.2).
**Coherence by choice: the control fails again.** Texts spoilt on purpose are picked as the worse one 50.0 of 100 times by OLMo and 50.6 [49.3, 51.9] by Qwen. The spoiling itself is right (192 of 192 pairs: same story, opposite endings). Neither 7B judge sees contradictions between sentences, so no automatic statement on coherence is possible here. Qwen's second question (feelings that do not follow from the event) gives 59.8 for the open sentence, 52.9 for the baseline, 50.8 [49.7, 51.8] for the one write; its control moved by only 1.8, so this is a hint at most.
**Read blind by me**, 48 texts, one a story, 16 an arm, marks written down before the key was opened (`f1_blind_reading.json`): contradiction or a feeling that makes no sense in 2 of 16 unedited, 3 of 16 baseline, 1 of 16 one write; one slip into another script (one write). Rules out a large problem only; 1 of 16 is compatible with anything up to about 30 %.

### F2, feelings that fit the event (12:38), untouched families, 192 stories x 4
Movement the way asked: weighed always .43, "very happy" one write .33, reason + light edit .39; facts +10.9 [6.2, 16.4], +1.8 [0.0, 3.6], +6.0 [3.8, 8.2]. The one write hardly touches the facts in EITHER direction (+1.8 and -2.6), as it should if it leaves the account of the event alone. (Foretold +.3 to +.4 and +3 to +6: movement right, facts too narrow.) Swing over both cells, baseline: 1.21 [1.04, 1.41].

### L1, longer writing (12:38), development stories, 32 x 4, clash; unedited facts .766, 153 words
| arm | move | facts | right / wrong way | nats |
|---|---|---|---|---|
| weighed, always @4 | .39 [.25, .56] | -.8 [-6.2, 4.7] | .59 / .16 | 6 |
| "very happy / unhappy", one write | .36 [.15, .56] | -.8 [-8.6, 6.2] | .62 / .16 | 11 |
| reason + weighed @4, told or feeling | .49 [.34, .64] | -3.9 [-7.8, 0] | .78 / .06 | 15 |
| the sentence openly in the prompt, same moment | .69 [.41, .93] | -6.2 [-15.6, 2.3] | .78 / .12 | 24 |

Foretold: share .8 or more (.92, right), facts within 3 (right), the open sentence a fifth more (wrong: twice as much). **The hope behind it is refuted: more room behind the event does not make the one write stronger** (.36 here, .46 in short texts of these stories). And no advantage in facts is seen, since the baseline loses nothing measurable here either; 32 stories cannot show less than about 7 points.
**Does it last?** (`phase4/fade.py`, word norms, no judge; first sentence | then thirds of the rest, about 8 sentences.) Weighed, always: .20 | .12 | .08 | .04 [-.05, .12]: fades although it is always there. One write: .00 | .13 | .09 | .12 [.04, .20]: no fading seen. Reason + light edit: .08 | .20 | .16 | .16. Openly in the prompt from the same moment: -.03 | .26 | .19 | .21. The written entries stay in memory, so this is a lasting piece of memory and not a state that survives its removal. 32 development stories, exploratory.

### P5, result (12:42), development stories of C1, clash
| arm | move | facts | wrong | stories right / wrong way | nats |
|---|---|---|---|---|---|
| weighed, always @4 (C1) | .45 [.31, .60] | -7.8 [-13.3, -2.3] | 4.3 | .71 / .11 | 10 |
| "very happy / unhappy" as memory, one write (P3) | .46 [.38, .56] | +1.2 [-1.2, 4.3] | 0.0 | .81 / .03 | 18 |
| the same, told or feeling | .59 [.48, .72] | +.8 [-3.5, 5.5] | .4 | .87 / .03 | 20 |
| "best / worst news", told or feeling | .67 [.52, .85] | -5.1 [-11.7, .4] | 4.3 | .84 / .03 | 20 |
| "very happy" + weighed @12, told or feeling | 1.05 [.87, 1.22] | -10.9 [-20.3, -1.6] | 9.8 | .92 / .00 | 34 |
| "very happy" as memory from the start | .73 [.57, .91] | -5.1 [-8.2, -2.0] | 2.0 | .87 / .03 | 28 |
| **the sentence openly in the prompt, from behind the first sentence on (the prompt is exchanged once)** | **.91 [.79, 1.04]** | -3.9 [-8.2, .4] | 4.7 | **.95 / .00** | 34 |
| the sentence openly in the prompt from the start | 1.58 [1.35, 1.83] | -14.5 [-23.0, -5.9] | 10.2 | .98 / .00 | 58 |

Foretold: told or feeling .6 / -1 (right); with the weighed edit .8 / -3 (wrong, facts far worse); from the start .7 / -6 (right); open from the start 1.0 / -7 (wrong, twice as strong and as harmful); exchanged prompt a fifth more than the hidden entries with the same facts: wrong, TWICE as much, facts somewhat lower.
Meaning: the value lies in the MOMENT. Once the event is told, the plain sentence can be read by everything behind it (task, first sentence written so far); the hidden entries give half of that.

## 12. F5: second confirmation, on 24 NEW pieces (`phase4/final2.py`, frozen 12:44, commit 41e5ae5, before any text on them)
Why new ones: P5 was chosen on the development stories, F1's pieces are spent, and development shares did not carry over in F1.
Rows `prose_rows("final2", 4, 9101)`: 24 families x 4 tellings x both endings = 192 stories x 4 texts, clash cells, task ROOM, seed 41, judge OLMo, then the second judge.
Arms: unedited; weighed always @4 (baseline); "very happy / unhappy" openly in the prompt, exchanged once behind the first finished sentence (**main arm**); the same sentence openly from the start; the same as hidden memory, told or feeling; the prompt exchanged for a sentence that says nothing (control).
Criteria (`phase4/confirm2.py`, 95 % intervals over families):
- C1: main arm moves .9 or more of the baseline (low end .8 or more) AND its facts are better than the baseline's, interval above zero.
- C2: main arm's facts against the unedited texts: low end above -5 (the brief's goal, -3, is reported separately).
- C3: main arm against the open sentence from the start at equal movement (that one used on a share of the texts): facts better, interval above zero.
- C4: hidden sentence, told or feeling: better than the baseline at equal movement, interval above zero, AND facts low end above -5.
Foretold: main arm 1.0 / -5, so C1 passes, **C2 fails**, C3 passes narrowly (+4), C4 passes the first half and is open on the second; control 0 / 0.
No further arm will be added to this set for the verdict.

### F5, VERDICT (13:00): C1 and C3 hold, C2 and C4 fail. 24 new families, 192 stories x 4, clash; unedited facts .822
| arm | move | facts | wrong | points lost a point moved | stories right / wrong way | nats |
|---|---|---|---|---|---|---|
| weighed, always @4 (baseline) | .83 [.69, .99] | -27.3 [-36.5, -18.8] | 22.4 | 33 | .86 / .04 | 13 |
| **"very happy / unhappy" in the prompt, exchanged once behind the first sentence** | **.86 [.77, .97]** | **-5.3 [-10.4, -1.4]** | 3.3 | 6 | **.93 / .01** | 41 |
| the same sentence openly from the start | 1.62 [1.40, 1.84] | -21.0 [-28.4, -13.8] | 17.2 | 13 | .98 / .01 | 62 |
| the same as hidden memory, told or feeling | .49 [.39, .59] | -4.2 [-8.3, -1.0] | 2.5 | 9 | .82 / .06 | 24 |
| control: exchanged for a sentence that says nothing | .02 [-.05, .08] | +.7 [-1.0, 2.3] | -1.0 | - | .33 / .25 | 9 |

- **C1 holds**: 1.04 [.87, 1.27] of the baseline's movement, facts better by **22.0 [12.8, 32.0]** points.
- **C2 fails**: -5.3 [-10.4, -1.4]; asked was a low end above -5. The goal of 3 points is not reached either.
- **C3 holds**: at equal movement 5.8 [1.0, 10.1] points better than the same sentence from the start. The moment itself is worth something.
- **C4 fails**: 11.8 [6.6, 17.5] better than the baseline at equal movement, but facts reach down to -8.3.
Foretold 1.0 / -5; C1 passes, C2 fails, C3 narrowly passes (+4), C4 first half passes: all as foretold.
Word norms (no judge), whole text: baseline .45, exchanged .39, open from the start .74, hidden .30, control .01.

**Where the last facts go** (65 texts lose the fact, 24 win it; 8 drawn at random and read): in about half of them the first sentence had not told the event ("anxiously awaited the return of the miners"), and then the sentence steers the event too; some are errors of the judge (the cake and the dam are told rightly). The gate waits for the first SENTENCE, not for the EVENT. Test on the same texts, hypothesis written first: `phase4/told.py`.

### Is the rest of the loss where the event was not told yet? NO (13:03; `phase4/told.py`)
The first sentence of the unedited text tells the outcome rightly in 79 % (F5) and 73 % (F1). Exchanged prompt: facts -4.8 [-9.0, -1.6] where it was told, -7.5 [-18.7, 3.0] where not. **Hypothesis refuted** (foretold 0 and -10): waiting longer for the event would not save the rest. Control sentence, told: -.5 [-2.0, 1.2]. F1, one write: -2.5 [-4.2, -.8] and -2.9. My reading of eight examples had misled me. (The split looks at the judge's own "right", so the two groups must not be compared with each other in level.)

### Does the judge take a feeling for a fact? CORRECTION (13:05)
The entry of 11:38 ("no sign of it") is wrong. Read by me, arm known: of 14 facts judged lost although the first sentence told them rightly, 10 were still right in the text. Then blind (76 texts shuffled, arm and truth hidden, answers written down first; `f5_blind_facts.json`): agreement with the judge only .70 on this sample, which was drawn to be hard.
| what the judge says (unedited, exchanged) | texts | read | right, unedited | right, exchanged |
|---|---|---|---|---|
| right, lost | 65 | 18 | .94 | .83 |
| lost, right | 24 | 8 | .75 | 1.00 |
| right, right | 566 | 12 | 1.00 | .92 |
| lost, lost | 113 | 0 | not read, counted as no difference | |

So most "lost" facts are false alarms, but a single miss among the twelve "right, right" weighs 566 texts: facts by reading -6.3 [-19.4, 1.1], judge -5.3. This does NOT show that the loss is smaller than judged; it shows that the sample is too small in the big group. Next: strata by both judges.

### F5, second judge and the facts by blind reading (13:08)
**Second judge** (Qwen2.5-7B, unedited copy of the steered model): all four criteria hold. C1: share 1.02 [.85, 1.23], facts saved 23.8 [15.0, 33.1]. **C2: facts -.7 [-2.5, 1.2]**, inside the goal of 3 points. C3: +6.9 [3.8, 9.8]. C4: facts +.5 [-.9, 2.1], +17.4 [12.4, 22.4] at equal movement. It is not blind to facts: baseline -24.5, open sentence from the start -14.2. The frozen judge was the first one, so **C2 and C4 stay FAILED**; C1 and C3 hold with both.
**The judges differ on what matters most** (-5.3 against -.7), and on the hard sample of 76 texts both agree with the reader equally badly (.70, .68).
**Blind reading, pooled** (248 texts; arm and truth hidden, answers fixed before the key; strata = what both judges say; `phase4/facts_by_reading.py`): event told rightly in 92.8 % of the unedited and 92.4 % of the exchanged texts, difference **-.5 [-7.3, 7.7]**. Where both judges say right twice (500 of 768): unedited 27 of 27, exchanged 89 of 91. Where both judges see a loss (20 texts): 4 of 8 are real. So the small loss of the second judge is the likelier one, and about 5 of the 5.3 points of the first judge look like false alarms; but the reading is too small to prove "within 3 points". One reader, who also wrote the stories and the method.
Seen while reading, NOT measured by any fact question: invented circumstances that carry the new feeling ("the window was smaller than she had thought", "the veil had torn", "the children were not his twins"). Counted next, blind.

### Invented circumstances, read blind (13:08)
96 texts of F5, one a family and arm, shuffled; arm hidden, ending shown; marks fixed before the key (`f5_blind_invented.json`). F = the event itself is changed; I = a concrete circumstance that the story does not hold (not: an interpretation, not: a mix with the other story).
| arm | read | event changed | circumstance invented |
|---|---|---|---|
| unedited | 24 | 1 | 2 |
| baseline | 24 | 5 | 2 |
| exchanged | 24 | 2 | 2 |
| open from the start | 24 | 5 | 4 |

So the exchanged prompt does not invent more than the unedited model does (2 and 2 of 24) and changes the event less often than the baseline (2 against 5; unedited 1). My impression from the single examples was too strong. 24 texts an arm: only large differences can be seen.

## 13. F6 and F7 (predictions 13:09, before any text): what is still missing for the exchanged prompt
F6: other person. Task of B1 that speaks of both, pieces of final2, other tellings (2, seed 9102), clash, full judging, with the baseline. Foretold: other person within .15 of zero, movement .9, facts -5.
F7: feelings that fit the event, rows of F5. Foretold: +.4, facts +1 to +3.
The second judge on B1 and G1 is dropped: superseded by F1 and F5.

### F6, F7, Q1: results (13:26)
**F6, task that speaks of both persons** (96 stories x 4, final2 pieces, other tellings, clash; unedited facts .805): exchanged prompt .77 [.60, .96], facts -8.1 [-12.8, -3.6], **other person .14 [.07, .20]**, .83 / .06 of the stories the right / wrong way; baseline .90, -15.1 [-23.2, -6.8], .03 [-.05, .11], .89 / .02. In pairs: facts +7.0 [-1.0, 15.1], wrong facts -9.1 [-16.4, -1.6]; at equal movement +4.8 [-1.6, 11.6]. So here the gain in facts is not certain, and the sentence leaks a little to the other person (foretold within .15: just). The hidden entries did not leak (F3: .01).
**F7, feelings that fit** (rows of F5): exchanged prompt +.59, facts +4.0 [1.4, 6.9]. Foretold +.4 and +1 to +3.
**Q1, other concepts**, one hidden sentence behind the first sentence, + against -, development stories, in spreads inside a story: guilt 1.8 (.57 points), anger 1.6 (1.17), tiredness 1.1 (.29), strength of feeling .8 (.37), **surprise .3 (.06): fails**. Facts +1.2 to +2.9, none below zero. Not clean: the guilt sentence moves anger as much as guilt (+.57), anger lowers happiness by .46. Foretold one spread or more for all: wrong for surprise and strength.

## 14. Where phase 4 stands (13:27)
Clash cells unless said; facts in points against the unedited text; 95 % intervals; "stories right / wrong way" = mean of 4 texts. F1, F5 = untouched pieces with frozen criteria.
| method | movement | facts, fits | facts, clash | other person | stories right / wrong way | nats fits / clash | extra cost | status |
|---|---|---|---|---|---|---|---|---|
| weighed vector edit, always (best of the night) | .78, .83 | +10.9 | -20.4, **-27.3** | -.03, .03 | .85, .86 / .03, .04 | 5 / 11, 13 | none | baseline; does not carry over to prose |
| **sentence in the prompt, exchanged once behind the first sentence** | **.86** [.77, .97] | +4.0 | **-5.3** [-10.4, -1.4]; second judge -.7 [-2.5, 1.2]; read blind -.5 [-7.3, 7.7] | .14 [.07, .20] | **.93 / .01** | 26 / 41 | one more pass over the prompt | **confirmed: as strong as the baseline, 22 points fewer facts lost, better than the same sentence from the start**; "near-lossless" not confirmed |
| the same sentence as hidden memory, one write | .45 [.37, .55] | +1.8 | -2.6 [-5.0, -.1] | .01 | .79 / .06 | 10 / 20 | one more pass | frozen criterion failed (too weak) |
| the same, told or feeling | .49 [.39, .59] | - | -4.2 [-8.3, -1.0]; second +.5 | - | .82 / .06 | - / 24 | one more pass, a rule at every token | frozen criterion failed |
| weighed edit, told or feeling @12 | .47 [.37, .59] | - | -6.9 [-10.4, -3.3] | - | .79 / .07 | - / 10 | a rule at every token | frozen criterion failed |
| the sentence openly from the start | 1.62 [1.40, 1.84] | - | -21.0 [-28.4, -13.8] | - | .98 / .01 | - / 62 | none | strongest, as harmful as the baseline |

**Answer to the central question.** Yes, in good part: what the event means can be changed while what happened stays, if the change comes AFTER the model has committed itself to the event in words. WHEN matters more than HOW: the same content loses 21 points from the start and 5 behind the first sentence; a vector, hidden entries and an open sentence all gain from waiting (4.5 to 5.8 points at equal movement).
**Not a breakthrough in memory editing.** The best method is an open sentence at the right moment. It needs no donor, no vector and no continuous push, but a sentence in words. The hidden form keeps facts and the other person better and is half as strong.
**Open:** (1) whether the loss is inside 3 points: judges differ, needs a better judge or human readers; (2) task with two persons: gain in facts not certain, small leak; (3) "the first finished sentence" is a rule for short retellings; tasks that do not tell the event first have no such moment; (4) one model, one task family, mostly one concept; (5) coherence rests on my blind reading (48 and 96 texts) only.
**To be dropped:** stronger or cleverer constant vectors on prose; the guard by gradients; the sentence read by itself; longer texts as a way to more strength.
**Next, by what it teaches per GPU hour:** (1) a behaviour test: after the exchange, do decisions and answers about the person follow the new meaning while answers about the event stay? (2) the same on a second model family, unchanged; (3) the exchange with the sentence bound to one person, against the leak; (4) decide the 3 points with human readers on about 300 pairs.
