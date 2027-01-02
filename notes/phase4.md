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
