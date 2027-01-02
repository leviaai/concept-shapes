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
