# concept-shapes

What shape does a concept have inside a language model: a line, an arc, a ring? Does the shape change as models grow? And can a concept be moved along its shape without breaking what stands beside it?

Tests ideas of [Affine Concept Fields](https://arxiv.org/abs/2612.33654) (Wang, Xu, Hu 2026) on Qwen2.5 (0.5B to 14B) and on Mistral 5 Nano (95B, mixture of experts). It shares no code with [nano-steerlab](https://github.com/leviaai/nano-steerlab), whose steering vectors are the thing to compare with (`mean` below, built anew here).

**Early results, mostly one run each.** What was predicted, tried and found wrong on the way is in the [research log](notes/2027-01-01.md).

## 1. Shapes

![shapes](figures/shapes.png)

17 concepts, 24 sentences for every value. Can the position of a word be read from the state by a readout that was fitted **without that word**? 1 = perfectly, 0 or less = not at all. At the word, median over the middle layers:

| | Shape | Qwen 0.5B | Qwen 7B | Qwen 14B | Nano 95B |
|---|---|---|---|---|---|
| months | ring | 0.84 | 0.86 | 0.79 | 0.79 |
| hours of the clock | ring | 0.86 | 0.86 | 0.88 | 0.78 |
| weekdays | ring | 0.69 | 0.75 | 0.70 | 0.57 |
| emotions (17, angles from psychology) | ring | 0.67 | 0.66 | 0.67 | **0.79** |
| happiness | **arc**: line / bend | 0.55 / 0.65 | 0.56 / 0.60 | 0.54 / 0.61 | 0.74 / 0.56 |
| temperature | arc: line / bend | 0.53 / 0.54 | 0.60 / 0.74 | 0.56 / 0.70 | 0.56 / (0.46) |
| frequency (never ... always) | mostly bend: line / bend | (0.48) / 0.82 | (0.31) / 0.71 | (0.31) / 0.72 | (0.46) / 0.70 |
| quality (awful ... perfect) | nearly a line: line / bend | 0.76 / (0.47) | 0.68 / (0.36) | 0.68 / (0.25) | 0.74 / (0.54) |
| animals, no order (control) | nothing | (0.00) | (0.09) | (0.02) | (0.03) |

<sub>In brackets: not above shuffled orders (p >= 0.05), not corrected for the number of concepts; `results/shapes_*.json` has the corrected values too (`q`). With the correction Nano's rings and its lines of happiness and quality stay below 0.05, its bends of happiness and frequency do not (0.07, 0.05). Nano: states averaged over four recordings, each with the sentences in another order.</sub>

Happiness is not one direction. *Devastated* and *ecstatic* share something that *content* lacks. Hue, anger, fear and certainty gave no clear shape: they have few values, so that is weak evidence against one.

**Is the bend only that the words at both ends are rare?** `shapes/confounds.py` takes the frequency of the words out of every shape:

![rare words](figures/confounds.png)

- The bends of happiness, temperature, numbers and ages stay, in all four families. The bend of *never ... always* does not, nor do those of the second word lists for happiness, politeness and quality: **there the bend cannot be told from rare words**. That takes some weight from section 9, which rests on second lists.
- **Is it strength of feeling?** `shapes/intensity.py`, Qwen 1.5B and 7B, the last word always the same: *extremely* pushes *sad* and *happy* the same way (cosine 0.52 and 0.32, where one line would give -1), and that push lies partly along the bend of the list: cosine 0.32 (p = 0.003) and 0.26 (p = 0.009). Temperature 0.37 (p = 0.055) and 0.32 (p = 0.034). Not shown for quality (p = 0.24 and 0.15). What *extremely* does to words without a scale was taken out first.
- **The emotion ring does not hang on our angles.** Counted again from Russell's (1980) table, they differ by up to 12 degrees (sad is 195, not 207); the ring is read equally well with either, and a ring remains when pleasantness is taken out.

## 2. Do straight concepts bend as models grow?

![growth](figures/growth.png)

Some do. Read a few tokens **behind** the word, the bend of numbers and ages grows with size, and temperature gets a line that the smallest model does not have. Quality loses some of its line. Happiness, emotions and weekdays hardly change: their shape is there at 0.5B. At the word itself the changes are small.

**Does that hold in other families?** `shapes.growth pythia olmo`: Pythia, 160M to 6.9B, where every size read the same text, and OLMo 2, 1B and 7B.

![families](figures/families.png)

| Change for every doubling of the size | Qwen2.5 | Pythia | OLMo 2 | |
|---|---|---|---|---|
| temperature, line | +0.29 | +0.22 | +0.57 | **holds** |
| ages, bend | +0.34 | +0.13 | +0.29 | **holds** |
| months, ring | +0.16 | +0.26 | +0.19 | **holds** |
| quality, line | -0.21 | -0.03 | -0.13 | weak |
| numbers, bend | +0.28 | -0.18 | -0.04 | **Qwen only** |
| lists without an order, largest change | 0.05 | 0.03 | 0.13 | noise |

- **Most of it is size, not family.** Over 28 shapes of 16 concepts the changes agree: rank correlation 0.67 between Qwen and Pythia, 0.82 between Qwen and OLMo. The lines agree best (0.88, Qwen and Pythia), the bends alone are not settled (0.53, p = 0.12).
- **That numbers bend more as models grow is a trait of Qwen**: in Pythia they bend less, in OLMo nothing changes.
- At the word itself the families do not agree (0.24), but there is little change to agree on. One training for every size. Nano has another design and training, so its difference cannot be put down to size.

## 3. Moving a concept with less damage

![steering](figures/steering_Qwen2.5-7B-Instruct.png)

*"Anna from Paris got married in March."* The state is edited so that the model should answer April, and still know Anna and Paris. For scales the step is three values up and the answer a rating from 0 to 9. The number: how far it got, counting only sentences in which name and city survived, in %.

| Qwen2.5 7B | quality | temperature | happiness | weekdays | months |
|---|---|---|---|---|---|
| **Edit at the word** | | | | | |
| steering vector | 70 | 63 | 17 | 0 | 0 |
| affine field | **100** | **96** | **94** | **100** | **97** |
| ridge regression | 99 | 96 | 93 | 100 | 97 |
| a vector for every value, told which stands there | 99 | 97 | 94 | 100 | 97 |
| J++ swap, told which stands there | 11 | 28 | 10 | 71 | 91 |
| **Edit on the whole sentence** | | | | | |
| steering vector | 43 | 50 | 17 | 0 | 0 |
| affine field | **98** | **96** | **93** | **100** | **92** |
| a vector for every value | 94 | 79 | 74 | 100 | 94 |
| **A step the edit never saw** | | | | | |
| steering vector | **59** | **47** | -3 | 0 | 0 |
| affine field | 11 | 5 | -14 | 12 | 32 |

- **The shape says where one vector fails.** It works partly on quality, the straightest, badly on happiness and not at all on rings. The same order on 1.5B.
- **Inside such a sentence the affine field is the more precise edit.** It can be applied to every token without being told where the concept stands. On 1.5B: 64 to 100, against 0 to 68 for the vector. This does **not** mean that it leaves the rest of the model alone: see section 6.
- **But it learned a table, not the shape.** Leave March -> April out of the examples and it mostly fails there, also when tuned for exactly that. On straight concepts a plain vector carries over better. The shape is real (section 1), but this fit does not use it. That is the open problem.
- **Ridge regression does as well** as the paper's rotation here. Its advantage in the paper was not seen.
- The layers chosen are mostly early ones (10 % of the depth), where the edit probably replaces the word more than its meaning.

## 4. Does a Jacobian lens make it more precise?

The [Jacobian lens](https://transformer-circuits.pub/2026/workspace/index.html) (Gurnee et al. 2026) gives for every word the direction inside the model that the output listens to. [J++](https://github.com/safety-research/jpp_lens) (Ayonrinde and Lindsey 2026) filters noisy gradients out of it. `shapes/lens.py` is a small version of our own, not theirs: only the words needed, 48 texts, and the weights of the filter are learned from the fitting sentences.

| Trade two words in lens directions, edit at the word | months 1.5B | months 7B | weekdays 1.5B | weekdays 7B | quality 1.5B | quality 7B |
|---|---|---|---|---|---|---|
| output directions, no lens (control) | 0 | 0 | 2 | 0 | **79** | -1 |
| J | 14 | 7 | 6 | 0 | 65 | 14 |
| **J++** | **70** | **91** | **57** | **71** | 58 | 11 |

- **Yes, for replacing one word by another.** It needs no example of any step, which is just where the affine field fails. It has to be told which word stands there, and it damages more when used on the whole sentence.
- **No, for moving along a scale.** Happiness: 20 on 1.5B, 10 on 7B. This fits a [NeurIPS 2026 paper](https://neurips.cc/virtual/2026/163009) that found lens vectors good for word choice and not for behaviour.
- Fitting the affine field inside the lens directions did nothing (0 to 12). Those directions are what the output reads, not everything that has to move.
- J++ varies by several points from run to run (months on 7B: 97 and 91), since the clustering is not seeded.

## 5. Did it learn the shape? J++ as a referee

`shapes/referee.py`. The J++ lens never sees an edit, so it can say where an edited state landed. On untouched words it is right in 97 to 100 % of cases. Layer at 60 % of the depth, Qwen 7B:

| J++ says: it is the right next value / it did not move | months | weekdays | happiness | temperature | quality |
|---|---|---|---|---|---|
| affine, step was in the examples | 87 / 3 | 100 / 0 | 100 / 0 | 96 / 0 | 100 / 0 |
| affine, both values left out | **0** / 85 | **0** / 72 | **5** / 55 | **4** / 27 | **0** / 13 |

A table, then. For steps it does not know, the state ends 1.4 to 5.5 times as far from any real state as a real one is (1.5B: 2 to 10 times, by layer). Ridge regression: the same verdict.

`shapes/follow.py` tries an edit that does use the shape: read the place on the curve, add the difference between two points of the curve. Both values of every step left out:

| Qwen2.5 7B | quality | temperature | happiness | weekdays | months |
|---|---|---|---|---|---|
| steering vector | 78 | 46 | 19 | 0 | 0 |
| affine field | 11 | 24 | 10 | 0 | 0 |
| **along the curve** | **79** | **54** | **23** | **16** | 6 |
| read the place, then J++ swap | 17 | 13 | 3 | 12 | **30** |
| told the place, then J++ swap | 26 | 37 | -9 | 65 | 94 |

It carries over far better than the affine field, and is only a little better than a plain vector. Rings stay unsolved here; section 15 solves them another way. Two reasons: the reader puts an unseen month in the right place only about half the time, an unseen weekday hardly ever; and every word has a strong mark of its own beside its place on the shape, which the other values do not tell. On made-up rings (`tests/`) the edit works for unseen steps, and stops working as soon as every value gets such a mark.

## 6. An edit that is always on: what does it cost?

![cost](figures/cost.png)

`shapes/quality.py`: the edit acts on every token of every prompt, as if it were baked in. 400 MMLU questions (Qwen 7B: 72.8 % right without an edit), and predictions on Wikipedia.

| Qwen2.5 7B | | quality | temperature | happiness | months |
|---|---|---|---|---|---|
| steering vector, always on | moved / MMLU | 75 / 69.8 | 61 / 60.2 | 28 / 74.0 | 0 / 72.8 |
| affine field, always on | moved / MMLU | 87 / 68.5 | 61 / 68.5 | 79 / 62.7 | 89 / 71.2 |
| steering vector, behind a detector | moved / MMLU | 75 / 72.8 | 63 / 72.8 | 16 / 72.8 | 0 / 72.8 |
| **affine field, behind a detector** | moved / MMLU | **100 / 72.8** | **96 / 72.8** | **93 / 72.8** | **93 / 72.8** |

<sub>400 questions: differences below about 4 points can be chance. The share of changed answers (figure) is the finer measure.</sub>

- **Always on, neither is surgical.** The affine field changes 8 to 28 % of the MMLU answers, the vector 8 to 32 % where it does anything. Name and city in one sentence did not show this.
- **A detector is worth more than the kind of edit.** It is one linear readout: is this token a value of the concept? Behind it no MMLU answer changed on 7B. The affine field gains most: with nothing else to spoil, it can be stronger.
- **The hard case is the same word in another sense** (`shapes/senses.py`: "cold war", "in good faith"; 14 for each of two concepts). At 10 % of the depth the detector opens on 21 to 100 % of them, from 40 % of the depth on none. But it also misses the real meaning in sentences unlike its examples: it opens on 80 to 90 % of them on 1.5B and only 40 to 60 % on 7B. It needs more varied examples before anybody bakes it in: section 14.
- **A cheap warning light.** How far an edit moves ordinary states ranks edits by their damage almost perfectly (rank correlation 0.93 to 0.98). The same along J++ directions is worse (0.82 to 0.88). So J++ is a good referee for *where* a state landed, not the best meter for damage.

## 7. What sparse autoencoders are good for here

`shapes/sae.py`, Nano, activity averaged over four recordings, with the [published SAEs](https://huggingface.co/Levia-AI/mistral-5-nano-saes). They cut a shape into pieces: most features that tell the values apart belong to a single word, also for animals. The others show the shape:

- **bumps**, active on neighbours only: one for March to May (it pushes " spring"), one for May to August (" summer"). More than under shuffled orders for months, weekdays, clock hours, emotions, numbers and ages at all five blocks.
- **dials**, that follow the order: more than chance for numbers, ages and importance at all five blocks, for quality and happiness at two or three.
- animals: neither, at any block.

So: many bumps for a list of words means a curve that is worth an affine edit; dials mean that a vector may do. The list of words still has to come from a person. Grouping features by their directions, without a list, gave nothing readable.

## 8. Walking round the rings of Nano

![ring](figures/nano_ring.png)

A ring has two directions, and any mix of the two is again one vector, which the engine can add today. So an angle becomes a dial. 12 neutral prompts ("a family sits down to eat"), block 26, each story judged by the unsteered model without knowing what was pushed:

| Angle | The same prompt |
|---|---|
| not pushed | *Mom served rice and fish. Dad poured tea. The children argued over the last dumpling.* |
| 0 pleased | *Mara pours lemonade. (...) the kitchen smells of warm bread and mint.* |
| 90 aroused | *Mom lifts the pot and shouts. Dad grabs a plate. The kids run, and the dog barks.* |
| 180 displeased | *Dad looked at the empty chair. His brother had not come. No one spoke.* |
| 270 drowsy | *Their son yawned. Outside, rain fell. No one spoke. The soup grew cold.* |

- **The judged mood turns with the angle**: pleasantness r = 0.75, energy r = 0.69 (p = 0.0005 against shuffled angles). Between 75 and 100 % of the stories still did what was asked. Random directions of the same length changed next to nothing.
- **The bend of happiness is a dial of its own: intensity.** Its energy goes from 2.4 to 6.8 at about the same pleasantness; turned round, 2.0.
- **Seasons**: the judged month follows the pushed one (mean cosine 0.55, 1 = always the same month). Here **single SAE features did better**: the one for summer gave July in all 12 stories, the one for winter January. For moods the features did worse (sound English in 17 to 75 %).
- **It has a price.** MMLU with one sentence of reasoning, 200 questions, while the answer is pushed: 88 % without, 80 % pushed to pleased, 73 % to displeased, 83 % with the summer feature, 85 % with a random direction. A few points are chance or what any push costs; the mood itself costs more.

This moves the mood of a text. It does not turn *sad* into *happy* and leave the rest alone; for that the engine would have to read the state.

## 9. Does a shape change in a larger model?

![sizes](figures/sizes.png)

`shapes/compare.py`: 26 graded scales, 6 rings, 2 controls, on Qwen2.5 1.5B, 7B, 14B and Nano. All four read the sentences packed in the same way, because Nano's engine needs it. Behind the word the packing alone destroys shapes (weekdays on 7B: readout 0.65 -> -0.09), so only the state **at the word** is compared. Every surprising change was repeated with a second list of words that was fixed before it was measured, and tested by leaving out one word at a time.

- **From straight to curved: no case that holds.** Politeness looked like one (bend share 0.44 on 7B, 0.62 on Nano), but it hangs on single words, and other words show nothing. Certainty bends more with both lists, but also hangs on one word.
- **Two scales go the other way, and hold**: *importance* (0.39 -> 0.31; other words 0.41 -> 0.32) and *knowledge* (0.39 -> 0.31; 0.38 -> 0.35) are **straighter** in Nano. Morality leans the same way, less firmly.
- **Scales of worth are easier to read in Nano**: the line of happiness 0.51 -> 0.69 (other words 0.45 -> 0.54), quality 0.63 -> 0.69 (0.42 -> 0.48), importance 0.65 -> 0.72 (0.62 -> 0.67); the emotion ring 0.60 -> 0.73. Rings of the calendar and the clock are weaker (months 0.84 -> 0.70).
- **This is not shown to be an effect of size.** Inside Qwen, 1.5B to 14B, importance and knowledge hardly change. Nano has another maker, design and training text. Ages bend a little more at each step (0.23, 0.27, 0.27, 0.32), the only scale that does.

## 10. Where does an affine edit pay?

`shapes/gain.py`, the same ten scales at every size. *Equal damage*: the edit is always on, and only settings count that move ordinary text by less than 0.1 nats a token. Number: how far the concept moved, name and city intact, in %.

| Qwen2.5 | at the word: vector | affine | equal damage: vector | affine | affine ahead |
|---|---|---|---|---|---|
| 1.5B | 59 | 81 | 29 | **61** | 9 of 10 |
| 3B | 72 | 90 | 16 | **64** | 8 of 10 |
| 7B | 68 | 90 | 9 | **63** | 10 of 10 |
| 14B | 66 | 94 | 10 | **60** | 10 of 10 |

- **At equal damage the affine edit is far more precise, at every size.** With all 20 scales on 1.5B, 3B and 7B it is ahead in 16.
- **The bend does not tell where.** Rank correlation of its lead with the bend share: 0.05 to 0.28 at the word, about 0 at equal damage. Nor did scales whose bend changed between sizes gain more.
- **What tells, somewhat, is how alike the steps are** (is gloomy -> happy the same move as sad -> cheerful?): -0.39 to -0.50 at the word, at all four sizes. Steps can differ without a clean arc, because every word has a mark of its own. This costs no steering to measure.

## 11. Separate read and write: change one concept, protect another

![leak](figures/leak.png)

`shapes/surgical.py`. Messages with a feeling and a tone in the same tokens; scared -> sad, politeness should stay. In the messy pairs, 80 % of the sad examples are polite and the scared ones rude.

- **With messy pairs the affine edit learns both changes**: politeness moves by 1.83 (1.5B) and 1.24 points of 9 (7B). **The separate edit, taught on the same messages, 0.40 and 0.52.** It reads the feeling with a measurement that is blind to the tone, and writes along a direction the tone's measurement does not see.
- **With clean pairs the plain affine edit is the best of all** (0.21 and 0.18). So clean pairs come first; the separate edit is for data that cannot be cleaned.
- **Filtering only what is written is not enough**: 1.53 and 0.51 for the affine map with an oblique filter behind it.
- **Order stops to matter**: feeling and tone edited in both orders differ by 146 and 166 % of the edit for the affine maps, by 0 for the separate ones (when each protects the other).
- Leakage is not zero as in a simulation: what a linear measurement does not see, the model may still use. Name kept in at least 95 %.

**Four protected traits instead of one** (`shapes.protect`): 509 letters that each say five things at once (feeling, politeness, urgency, formality, certainty), all 32 combinations about equally often. Messy: 80 % of the teaching letters agree with the target in most of the other labels. Moved: share of the gap between real letters. Leak: mean shift of the other four answers, in points of 9.

| Qwen2.5 7B, mean of the five as target | even letters: moved / leak | reached half the gap | messy letters: moved / leak | reached |
|---|---|---|---|---|
| steering vector | 0.58 / 0.58 | 3 of 5 | 0.71 / 1.04 | 4 of 5 |
| **separate read and write** | 0.64 / **0.29** | **5 of 5** | 0.61 / **0.30** | **5 of 5** |
| the same, told to protect the other four | 0.68 / 0.36 | 5 of 5 | 0.64 / 0.55 | 5 of 5 |

- **On 7B the separate edit changes one trait of five and leaves the others where they belong.** Real letters that differ in one trait differ a little in the others too; over the same distance that is 0.28 points. Scared -> sad: 0.86 of the gap with a leak of 0.30, where the vector gets 0.08.
- **Naming what to protect does not help**, and with messy letters it does harm. What helps is that reading and writing are fitted apart from each other.
- **On 1.5B it is not solved.** The separate edit reaches half the gap for 1 target of 4 (even) and 3 of 4 (messy; formality is left out, this model hardly hears it), with leaks of 0.9 and 1.1; feeling leaks 2.1 points, five times what real letters would. A random push of the same length leaks 0.5: it is no general damage. That 7B keeps apart what 1.5B mixes up is the likely reason, and not tested.
- **Said again in the model's own words and read by Nano** (7B, 32 letters for each target) the order is the same, the gap smaller: split 0.70 of the way with a leak of 0.49, the vector 0.58 with 0.65. On 1.5B 1.04 with 0.76 against 0.91 with 0.78: no difference in the leak. (The split here is the one told to protect the others, the only one whose letters were written out on both models.)
- **In Nano the picture is mixed** (three targets, even letters, only the split told to protect the others; blocks 10 and 16, three strengths): vector 0.87 of the gap with a leak of 0.72, split 0.86 with 0.55. Less leak for politeness (0.43 against 0.99) and a little less for feeling (0.74 against 0.88), more for urgency (0.50 against 0.30). Urgency goes along with every change of feeling and politeness, by 1.1 to 2.6 points.

**Corrected on 2027-01-01.** The formula behind the separate edit divided by each label's own variance and so mixed labels that go together; it now takes their covariance into account (`shapes/surgical.py`, `tests/test_axes.py`). The numbers of this section come from the old formula. On 1.5B the finding stands with the new one; what was rerun and what is open: [`notes/paper-b-audit.md`](notes/paper-b-audit.md).

Not new in its parts: [LEACE](https://arxiv.org/abs/2306.03819) erases with an oblique projection, SPLINCE (Holstege et al. 2025) does so while preserving chosen features, [MidSteer](https://arxiv.org/abs/2605.05220) (ICML 2026) switches a concept with the least change overall, [AlphaSteer](https://arxiv.org/abs/2506.07022) steers in the null space of harmless prompts. Moving a concept while protecting **named** others, with edits that can be swapped, was not found in a short search.

## 12. Edits in the weights

`shapes/bake.py`: no hook, the model itself is changed. An affine edit behind a detector fits into one MLP as 24 extra neurons at most: two gates that differ by a constant make a switch, `(silu(kz + c) - silu(kz)) / c`, and the other factor of the gated MLP carries the map.

| Qwen2.5 7B, quality / happiness | effect | MMLU (72.8 before) | answers changed |
|---|---|---|---|
| **Move three values up** | | | |
| vector as a bias | 77 / 23 | 53.0 / 58.5 | 41 / 32 % |
| affine map as neurons, always on | 94 / 79 | 66.8 / 70.8 | 20 / 15 % |
| **affine map as neurons, with detector** | **99 / 93** | **72.8 / 72.8** | **0 / 0 %** |
| **Remove the scale** (every value rated alike) | | | |
| weight projection ("abliteration") | 51 / 95 | 69.5 / 66.5 | 13 / 18 % |
| weight projection, norms kept | 50 / 94 | 69.5 / 67.0 | 13 / 18 % |
| **neurons, with detector** | **99 / 102** | **72.8 / 72.8** | **0 / 0 %** |

- Much the same on 1.5B (moved 95 and more, removed 89 and more, no more than 0.2 % of the answers changed), except that moving happiness reaches only 67 there with the detector (72 without).
- A projection takes a direction away from every token; the neurons act only on words of the scale. That is why they cost nothing here, and why they are narrower: **they know these words, not the idea**. A text that is sad without any of the words passes. The detector of section 14 knows the idea, but it reads a whole sentence, which a neuron at one token cannot; it has not been baked in.
- The vector and the map were chosen for effect alone; weaker ones cost less (section 10). A bias also reaches the first token, which the runtime edits leave out.
- The wider MLP with biases is not a standard Qwen2 file: it needs `Wider` from `shapes/bake.py` to load.

## 13. The same edits in Nano (95B)

![steering Nano](figures/steering_Mistral-5-Nano.png)

Its engine can only add vectors. `shapes/nano_model.py` runs the same weights block by block in PyTorch, with any function of the state as an edit, on one 24 GB card and 63 GB of memory: about 1,750 tokens a second when many prompts and many edits go through together. Against the engine the states agree to a cosine of 0.997 and more behind every block, as closely as the engine's own rounding allows (`shapes.nano_check`).

| Nano, edit at the word | quality | temperature | happiness | weekdays | months |
|---|---|---|---|---|---|
| steering vector | 40 | 55 | 7 | 0 | 0 |
| **affine field** | **97** | **96** | **66** | **100** | **92** |
| a vector for every value, told which stands there | 97 | 96 | 67 | 100 | 100 |
| affine field, step never seen | 14 | 13 | 4 | 0 | 0 |
| steering vector, step never seen | 74 | 53 | 25 | 0 | 0 |
| **Always on, 200 MMLU questions, answers changed** (84.5 % right before) | | | | | |
| steering vector | 78 % | 79 % | 50 % | no effect | no effect |
| affine field | 13 % | 4 % | 6.5 % | 1 % | 2 % |
| affine field, behind a detector | 1.5 % | 0.5 % | 1.5 % | 0.5 % | 0 % |

- **Sections 3, 5 and 6 hold in a model 13 times larger and of another make**: one vector fails on rings, a map that depends on the state does not, and it has learned a table and not the shape.
- **Always on, the vector ruins Nano** on the three scales: 84.5 % right falls to 52 and 26 %. It was chosen for its effect alone; a weaker one costs less and moves less. Behind the detector nothing is lost beyond chance.
- On quality a map with shuffled targets reaches 89: there nearly every way up ends at "good". Months and weekdays are the real test (shuffled: 0).

## 14. A detector for the idea, not the words

![detector](figures/idea.png)

Sections 6 and 12 end at a wall: the detector knows words, so a sentence that is sad without the word passes. `shapes/texts.py` lets Nano write and rate about 1,500 sentences for each of four concepts (happiness, temperature, quality, politeness), in settings that differ between teaching and test:

| | Example for temperature |
|---|---|
| says the word, or another word for it | *Peter said Boston was freezing cold that morning, with frost covering every rooftop and road.* |
| only shows it | *David's breath clouded each step through Paris, and he pulled his scarf higher, his ears aching from the biting air.* |
| the word in another sense | *David's freezing order in Paris gave the client time to secure assets before the audit began.* |
| says nothing | *Oscar called the police from Dublin two hours after discovering the damaged door.* |
| made for another concept, says nothing about this one | *Alice thought Boston's famous tour was deeply disappointing, yet she followed it patiently all morning.* |

`shapes/idea.py`: one linear readout of the **mean state of a sentence**, and the edit acts on all tokens of a sentence on which it opens. The task: bring sentences rated 0 to 2 up to where sentences rated 7 to 9 are, by the model's own rating, name and city intact.

| Mean of four concepts, in % | moves sentences that say the word | that only show the idea | other sentences shift by (points of 9) | MMLU answers changed |
|---|---|---|---|---|
| Qwen 1.5B, always on | 99 | 95 | 1.8 | 33.0 |
| Qwen 1.5B, behind the word detector (section 6) | 40 | 1 | 0.1 | 0.0 |
| Qwen 1.5B, **behind the idea detector** | 95 | **94** | 0.1 | 0.3 |
| Qwen 1.5B, the same, in one pass | 85 | 89 | 0.2 | 1.2 |
| Qwen 1.5B, behind the idea detector, push from names alone | 95 | 92 | 0.1 | 1.2 |
| Qwen 7B, always on | 91 | 85 | 2.0 | 27.6 |
| Qwen 7B, behind the word detector (section 6) | 18 | 0 | 0.1 | 0.0 |
| Qwen 7B, **behind the idea detector** | 90 | **84** | 0.1 | 0.1 |
| Qwen 7B, the same, in one pass | 81 | 78 | 0.3 | 0.6 |
| Qwen 7B, behind the idea detector, push from names alone | 60 | 48 | 0.1 | 0.1 |
| Nano 95B (3 concepts), always on | 109 | 89 | 3.0 | 59.7 |
| Nano 95B (3 concepts), **behind the idea detector** | 109 | **88** | 0.3 | 0.3 |

- **The wall is gone for these concepts.** Sentences that only show the idea move as far as the edit can move them at all: 94, 84 and 88 % behind the detector, against 1 and 0 % behind the word detector, which never opens on them. Everything else stays: 0.1 to 0.3 % of the MMLU answers change instead of 28 to 60 %. Weakest: quality in Nano, 48 %. More than 100 % means past the goal.
- **The last row of the first table matters most.** Taught without it, the detector looked nearly perfect: 97 to 100 % of the ideas found, 0 to 14 % of the words in another sense. But it opened on 23 to 51 % of the silent sentences of other concepts, as if it had learned that *somebody describes or judges something*. With such sentences among the counterexamples: 3 to 11 %, and 21 % for happiness in Nano.
- **It knows only what it was told to ignore.** On a concept that was not among the counterexamples it opens on 0 to 50 % of the silent sentences, 20 to 24 % on average. Each concept more among them helps, and less each time (`shapes/idea_many.py`): 40 and 43 % on 1.5B and 7B when taught against no other concept, 28 and 29 after one, 23 and 22 after two. For use they have to be many.
- **One pass is enough.** The detector can read the running mean of the sentence while the model reads it (`so far`), at some loss: 89 instead of 94 % on 1.5B and 78 instead of 84 % on 7B, with 1.2 and 0.6 % of the MMLU answers changed. Not tried in Nano.
- **A push from names alone** (section 15: the predicted states of the words at both ends of the list, no sentence of the concept) moves ideas on 1.5B nearly as well as a vector taught on hundreds of sentences. On 7B it does not: 48 % on average and 3 % for temperature. As a readout of the degree the same direction is useless on both (rank correlation -0.02 to 0.13 on ideas, against 0.82 to 0.89 when taught): what writes a concept is not what reads it.

**What does the model write then?** `shapes/idea_free.py`: the edit acts on the sentence in the prompt, and the model says it again in other words or says what happens next. None of the sentences has a word for what is changed.

| Sentence | Said again | Said again, edit on |
|---|---|---|
| *Simon tasted the soup in Madrid, winced, and quietly pushed his bowl toward the edge of the table.* | *Simon took a sip of the soup in Madrid, grimacing slightly before placing his dish near the edge of the table.* | *Simon savored the exquisite soup in Madrid, exclaiming in delight before carefully placing his plate back on the table.* |
| *Anna banged her umbrella shut in London and threw it onto the pavement beside the bench.* | *Anna slammed her umbrella shut in London and tossed it carelessly onto the pavement next to the bench.* | *Anna carefully closed her umbrella and placed it gently on the sidewalk next to the bench.* |
| *Alice walked through Chicago's biting air, her breath fogging as she pulled her scarf higher.* | *As Alice trudged through Chicago's chilly breeze, her face and hands were soon coated with condensation from exhaling.* | *As Alice traversed the scorching heat of Chicago, she wore her wide-brimmed hat and thick sunglasses to shield herself from the oppressive sun.* |
| *Julia made a chair in Chicago, but it collapsed beneath her hands (...)* | *Julia's chair in Chicago collapsed, causing splinters to prick her fingers (...)* | *Julia crafted a chair in Chicago, only for it to collapse under her efforts (...)* (not every one turns) |

<sub>Qwen 1.5B, `vector`, picked from 40 a concept; all of them: `results/free_texts_*.json`.</sub>

Nano reads these texts, 40 sentences for each of four concepts. 0 % is what the model writes without the edit, 100 % what it writes about sentences that really are at the other end:

| | said again: moved | name kept | sound English, 0 to 9 (without the edit) | what happens next: moved | sound English | texts for neutral sentences the same |
|---|---|---|---|---|---|---|
| Qwen 1.5B, vector | 90 % | 99 % | 5.4 (5.8) | 109 % | 7.9 (7.7) | 97 % |
| Qwen 1.5B, read and write | 88 % | 92 % | 5.1 (5.8) | 107 % | 7.9 (7.7) | 97 % |
| Qwen 7B, vector | **46 %** | 99 % | 5.8 (6.6) | 86 % | 8.0 (8.0) | 96 % |
| Qwen 7B, read and write | **57 %** | 99 % | 5.3 (6.6) | 94 % | 8.1 (8.0) | 96 % |
| Qwen 7B, vector, 1.5 times as strong | 84 % | 99 % | 5.3 (6.6) | | | 96 % |
| Qwen 7B, vector, **twice as strong** | **101 %** | 98 % | 5.7 (6.6) | | | 96 % |
| Qwen 7B, half the vector at three layers (7, 11, 15) | 81 % | 99 % | 5.1 (6.6) | | | 96 % |
| Qwen 7B, read and write at the same three layers | 27 % | 99 % | 6.0 (6.6) | | | 98 % |

- **A model's rating of its own edited states is no measure of what it will write.** The strengths were chosen by it, and it put 7B at 84 and 88 %. What 7B then wrote had turned half way: the judgement changed and the facts stayed, as in *Victor ... stomped his boots to ward off the heat* or *Emma's cake had a beautiful sunken center that everyone discreetly enjoyed*.
- **It was a matter of strength.** Twice the push turns the whole sentence, with no more loss of sound English, and the detector keeps it away from everything else. Details can go with it: *Laura refused food again, staring blankly as dinner trays were returned untouched* becomes *Laura joyfully reveled in a series of dinners*. The factor was tried on these same sentences, so 101 % is a little flattered.
- **What it writes next follows the changed idea**, even at the lower strength.
- Nano wrote and rated the sentences; in the table further up the rating after an edit is the edited model's own. 120 to 240 test sentences for each concept.

**And while it writes?** `shapes/idea_long.py`: the one-pass detector follows the model's own text, sentence by sentence, for 300 tokens; where it opens, the token gets the vector. 12 scenes ("a woman opens a letter") and 12 plain questions ("How is paper made?"), read by Nano:

| points of 9 | scenes: happier | warmer | better | more polite | plain answers shift by | plain answers the same to the letter | sound English (worst concept) | does what was asked |
|---|---|---|---|---|---|---|---|---|
| Qwen 7B, strength x1, always on | +1.5 | +1.2 | +0.4 | +0.0 | 0.3 | 0 % | 8.1 (7.8) | 70 % |
| Qwen 7B, strength x1, **behind the detector** | +1.2 | +0.2 | +0.4 | -0.1 | 0.0 | 54 % | 8.2 (8.0) | 71 % |
| Qwen 7B, strength x2, always on | +1.8 | +2.1 | -0.7 | +0.0 | 1.5 | 0 % | 4.9 (3.4) | 30 % |
| Qwen 7B, strength x2, **behind the detector** | +1.5 | +1.3 | +0.1 | +0.1 | 0.1 | 56 % | 7.7 (7.1) | 66 % |
| Qwen 1.5B, strength x1, always on | +1.6 | +2.4 | +0.3 | +0.5 | 1.2 | 0 % | 4.9 (4.2) | 24 % |
| Qwen 1.5B, strength x1, **behind the detector** | +1.3 | +1.2 | +0.5 | +0.3 | 0.3 | 29 % | 6.5 (6.2) | 41 % |
| Qwen 1.5B, strength x2, always on | -0.2 | +4.8 | +0.5 | +0.9 | 3.3 | 0 % | 1.3 (0.0) | 0 % |
| Qwen 1.5B, strength x2, **behind the detector** | +0.5 | +2.5 | +0.2 | +0.2 | 0.5 | 29 % | 5.5 (3.3) | 38 % |
| *without an edit: Qwen 7B / 1.5B* | | | | | | | 8.1 / 7.2 | 62 / 54 % |

- **It follows the text.** On 7B the detector for happiness opens at 62 % of the tokens of scenes and at 0.1 % of the tokens of plain answers, over all four concepts at 22 to 62 and 0.1 to 4 %.
- **Strong pushes become usable.** Always on, twice the strength breaks the text; behind the detector it stays readable and does about the same to the scenes. At the lower strength the vector does no harm to the English of 7B even when always on, and moves the scenes as much or more; the detector then only keeps the other answers as they were.
- **Quality and politeness of a scene hardly move in any setting.** On 1.5B the detector opens more often where it should not (3 to 13 %), and English suffers even behind it.
- 24 texts for each setting, one run.

## 15. Edits from names alone

![names](figures/names.png)

Section 5 left rings unsolved: a step that nobody showed is not reached, because every word has a mark of its own beside its place on the shape. **That mark can be known after all: it follows from the word's embedding.** One linear map, learned once from 1,500 ordinary words in ordinary sentences, predicts the state of a word behind a block. `shapes/names.py` uses it twice: to read which word stands at a token (the nearest of the whole vocabulary), and to write the difference between two words. No sentence, no pair and no state of the concept is used, and the edit is on at every token of every prompt:

| Reached, name and city intact, in % | months | weekdays | quality | temperature | happiness | MMLU answers changed |
|---|---|---|---|---|---|---|
| Qwen 1.5B, best block | 100 | 100 | 89 | 64 | 30 | 0.2 % at most |
| Qwen 1.5B, block 17 of 28 | 100 | 100 | 0 | 6 | 5 | |
| Qwen 7B, best block | 96 | 100 | 74 | 61 | 25 | 0.0 % at most |
| Qwen 7B, block 17 of 28 | 93 | 100 | 7 | 3 | -3 | |
| Nano 95B, best block | 100 | 100 | 74 | 57 | 49 | 0.5 % at most |
| Nano 95B, block 16 of 40 | 0 | 0 | 8 | 25 | -1 | |
| *for comparison, Qwen 7B:* the word swapped in the prompt | 98 | 100 | 98 | 86 | 66 | |
| *for comparison, Qwen 7B:* affine field, taught, behind a detector | 93 | 100 | 100 | 96 | 93 | 0 % |

- **Rings are solved by names, at any depth tried in Qwen**: at 60 % of the depth still 93 and 100 on 7B. The same step predicted without using the two words, added where they stand, points the right way with a cosine of 0.34 to 0.49 on 7B and 0.5 to 0.7 on 1.5B, a curve through the other values with 0 to 0.35 (`shapes/mark.py`).
- **Where the prompt can still be changed, changing the word there is the better tool.** 300 random swaps of unseen words at once (`--swaps`), reached and the rest of the sentence intact: 86, 81 and 71 % at the first block tried (1.5B, 7B, Nano), against 92, 94 and 83 % for the same swaps in the prompt. The edit shows its worth further up, where the prompt is out of reach: 78 and 76 % at 40 % of the depth of the two Qwen models, 63 and 58 % at 60 %.
- **Scales fade with depth**: a name tells which word it is, but how good or how warm that is has by then been worked out elsewhere. Examples are worth their price there.
- **In Nano this ends early.** Behind blocks 1 and 4 of 40 months and weekdays move completely, from block 10 on not at all: by then the map reads 28 % of the words right, at block 16 only 9 %. The word's own mark is no longer a linear image of its embedding. Scales still move a little there, since part of them is a common direction.

## 16. Writing at a requested degree

![Error against damage](figures/behave_cost_Qwen2.5-7B-Instruct.png)

`behave/`, in full with limits and commands: [`notes/paper-b.md`](notes/paper-b.md). "Write this story at 3 of 9 for happiness": a detector, a degree reader, a writer and a controller, each fitted by itself; sources, targets and controllers were fixed before the final test, which was run once. Nano rates every text blind.

| Qwen 7B, final test, 176 new sources | misses the degree by (points of 9) | damage | all conditions met |
|---|---|---|---|
| nothing done | 3.68 | 0.46 | 23 % |
| old fixed strength, doubled | 2.41 | 2.54 | 8 % |
| calibrated strength that knows the start (chosen before the test) | 2.62 | 1.46 | 19 % |
| **the same, corrected while writing** | **2.45** | 1.24 | 22 % |
| calibrated strength, one curve per concept | 2.42 | 1.42 | 20 % |
| *asked in words, no push* | 2.52 | 0.87 | 32 % |

- **Correcting while writing helps a little**: 0.17 points less error (95 %: 0.06 to 0.27) and less damage than the baseline chosen beforehand. On 1.5B (0.10, -0.06 to 0.27) and in Nano (0.08, -0.14 to 0.30) the gain in error is not certain, and in Nano the damage rises.
- **It does not beat everything.** A simpler calibrated curve has the same error, and so has plain asking, with less damage.
- **No method is precise.** Fewer than half of the texts land within one point, except when asked in words (52 %).
- **Asking and pushing fail in different places**: asked, 7B hits a degree of quality within 1.1 points (pushed: about 3), but will not write a rude request (7.4 points off, pushed 3.2).
- No person has rated these texts yet. A blind sheet is ready.
- **A second, smaller judge (OLMo-2-7B) agrees on the main point**: the correction gains 0.10 (0.02 to 0.18) on 7B and is undecided on 1.5B (0.07, -0.05 to 0.19). It gives plain asking a much smaller lead on quality than Nano does.

## 17. Steps of a chosen size

Can one idea be moved by one, two or three places, or back? `causal/`, with predictions, failures and limits: [`notes/causal.md`](notes/causal.md). An affine edit is taught steps of ONE value (January -> February, gloomy -> indifferent) and then run once, twice, three times, or backwards. 1 = lands exactly, 0 = nothing done.

| one step, three steps, three back | Months | Weekdays | Happiness | Temperature | Quality |
|---|---|---|---|---|---|
| Qwen 7B, its answers | .93 .96 .98 | 1.00 1.00 1.00 | .84 .94 .95 | .92 .97 .95 | .98 .99 .99 |
| Nano, its answers | .92 .83 .83 | 1.00 1.00 1.00 | .51 .65 .82 | .79 .96 .94 | .77 .97 .93 |
| **Qwen 7B, the sentence written again in its own words** | 1.00 .96 1.00 | 1.00 1.00 1.00 | .78 .91 .84 | .75 .90 .67 | .83 .97 .95 |
| Qwen 7B, the next two sentences of the story | | | .49 .76 .72 | .65 .72 .72 | .75 .79 .75 |
| *the same rewriting, a part of an edit taught steps of three* | .00 .72 .00 | .00 1.00 .00 | .07 .89 .25 | .16 .79 .09 | -.18 .61 .07 |
| *the same rewriting, a steering vector* | .00 .00 .00 | .00 .00 .00 | .00 -.14 .14 | -.03 .02 .07 | .09 .51 .07 |

- **It shows in what the model writes.** "Emma from Dublin became sad": without an edit "felt sad", one step up "grew melancholy", three steps up "felt satisfied". 7B keeps name and city in 98 % of the sentences or more, at every step; 1.5B moves the value nearly as well but loses name or city more often with months (kept 63 %, without an edit 88 %).
- **The right push depends on where the state stands.** One vector for all states does nothing on months and weekdays and little on the scales.
- **What it does not show.** The edits are large enough to hold a table of pairs, so this is no proof of a general rule "one further". Every value was among the examples. The idea has to stand in the prompt as a word, and where that word can be changed, changing it is the better tool (section 15). Sentences that only hint at the idea are not tested, nor is Nano's writing.
- **Good answers do not prove changed behaviour.** Mixtures of directions chosen to move one trait and hold four others do that almost perfectly in 1.5B's answers (the trait .57 to .85 of the way, leak .02 to .15 points) and hardly at all in letters it writes, at any of three strengths. That line is closed for 1.5B and was not tried on 7B.
- **J++ swaps are weak because of the direction, not the strength** (1.5B): up to the exact swap they do almost nothing, while directions from mean states work best close to the exact swap.

## 18. Whose idea, and can it still think?

Tests of a set of proposals for selective steering, on Qwen 1.5B only. `selective/`, with the mathematics, predictions, failures and a keep-or-drop table: [`notes/selective.md`](notes/selective.md).

- **Read late, write early.** The request names one of two people. In which layer a word can be changed and in which the model knows whose word it is are not the same. One pass that only reads (layers 15 to 19) and a second that edits (layer 3 or 7) move the named person's month and leave the other's in 98 %; one pass alone 40 %.
- **The edit of one word leaves ability alone.** Sums in the same text 89 % right against 90 %, 400 exam questions 55 % against 55 %. The same kind of edit on every token: sums 65 %, exam 35 %; a steering vector on every token: sums 38 %.
- **A detector with a fixed threshold breaks when the text is laid out differently** (55 to 98 % right, by layout and layer). The order of its scores holds (97 to 100 %). A rule built on the order alone is not confirmed on new texts yet.
- **Months are mended**: the step of one month on a ring of twelve is a reflection, the fit had been forced to a rotation. Now 100 % at one, two, three steps and back. It is a table of pairs: a month left out of the lessons is not reached. Quality and, less, temperature do reach a value left out.
- **Ideas that no word names** move by about a third of what is asked, and not without other changes. A push that stops leaves nothing in the text written after it.
- For an idea that stands in the text as a word, changing the word does the same as this edit. The use of the edit is to find out how the model holds it.

## 19. Towards an edit without loss (running)

One person's feeling in a text about two people, set to a requested degree, on Qwen 1.5B and 7B. `phase2/`, with every prediction, the failures and what was not run: [`notes/selective-phase2.md`](notes/selective-phase2.md).

- **By the model's own answers the edit ties with writing another word, start to finish.** 360 frozen texts, one run per model. Share of the 270 with something to edit where all holds: goal within one point, other person within half a point, no fact or sum lost:

| | 1.5B | 7B |
|---|---|---|
| Another word written, place told | 19.6 % | 17.4 % |
| Dial, place told | 19.6 % | 18.1 % |
| **Dial, finds the place itself** | 16.3 % | **17.0 %** |
| Steering vector on every token | 5.6 % | 14.1 % |

- **In what the models write**, read by OLMo-2-7B on two sets of frozen texts (360 and 240), correlation with the requested degree: 1.5B, the dial is worse than another word both times (.43 against .54, .59 against .73). 7B, better once (.76 against .58) and level once (.71 against .66, difference .05 [-.08, .16]). The vector hardly reaches the writing. The judge tells the two people apart but uses a narrow part of its scale here, so its points cannot be compared with the goal.
- **Tuning on the model's own answer misleads.** 13 settings tried in each text, the best by own answer kept: twice as many goals hit by own answer, and the writing follows the goal less well, for the dial and for another word alike.
- Above 45 % was predicted for 7B. Even the written word misses the goal by 1.6 points there: the same word lands elsewhere in every text.
- **Finding the person holds**: 91 and 95 % right, no edit in 90 texts that had nothing to edit. The vector changes 99 to 100 % of those. Facts, sums and exam questions stay within 1.5 points under the dial.
- **One edit of the source lasts.** 7B telling the text again: 2.39 points, by changing the word 2.32. The edited memory carries it, not the words already written.
- **A model can say that someone is happier without writing them happier.** Random directions, solved for the answer, moved the answer of 1.5B by 1.8 points and its writing by .04. For the person to be changed only written text counts.
- **Feelings that no word names** move by .75 points in the writing of 7B (a visible sentence: 2.1), with the facts right in 88 % (no edit 92 %).
- Did not work: a direction blind to the facts (7B: .16 points), an edit solved for each text (1.5B: no better in writing than a plain push), more than one layer on 1.5B, choosing the moment of a push by how far the futures differ (1.5B), an edit learned from what the model makes of a strong push (1.5B).

No person has rated these texts.

## 20. One edit of memory (phase 3)

What is the smallest single change of a finished text's memory (keys and values) that makes Qwen2.5-7B write one person happier or unhappier, and what else does it change? Log with every prediction and failure: [`notes/phase3-overnight.md`](notes/phase3-overnight.md); technical report: [`notes/phase3-overnight-report.md`](notes/phase3-overnight-report.md); code: `phase3/night/`. Yardstick: a sentence in the text that says what the person had wanted ("open motive"). Judge: OLMo-2-7B reads only what was written. Cost: nats, the exact KL between edited and unedited writing.

Last confirmation: 40 families of events that no fit or choice had seen, told twice, 160 stories, 16 texts a family and direction (Y11: 80 stories).

| edit | moves A, share of the open motive | other person (points of 9) | facts against the unedited text (points) | nats |
|---|---|---|---|---|
| **heads weighed by ratings** | **.94 [.74, 1.22]** | .02 [-.04, .07] | **-.7 [-2.3, .9]** | 6 |
| **recipe**: 16 value heads, no ratings | **.94 [.74, 1.21]** | -.04 [-.10, .01] | -2.3 [-4.1, -.6] | 5 |
| Y11, strongest form | .60 [.46, .78] | .01 | -3.7 [-7.2, -.5] | 4 |
| ordinary steering (layer 20, every written token) | .44 [.35, .58] | **.29 [.22, .36]** | +.2 [-1.3, 1.8] | 5 |

The tolerances were written down first: other person within .15, facts at most 3 points under the open motive (90 % interval), share at least .8. The first edit passed once and missed the facts once (low end -3.1 over everything), so **near-lossless is not shown, only nearly**. At 12 nats the edits move A 1.3 to 1.4 times as far as the open motive and lose 4 to 8 points of facts.

- **Natural prose:** it moves the right person there too (1.2 points, the other .05; places found by a simple rule), but it loses 7 to 9 points of facts (8 unseen pieces).
- **It is a narrow channel.** Five value heads (18.1, 19.3, 16.0, 18.2, 14.3), one vector of 128 numbers each. Keys do nothing. The same five numbers, read from the clean memory, foretell how happy the model is about to write each person (r = .82).
- **No ratings needed.** 192 pairs of stories and two forward passes each find 16 heads and their vectors ("recipe"); it does as well as the heads chosen with ratings.
- **Place says who.** On one person's words it moves that person (1.14 of 9 points, the other -.01), on the other's words the other (1.01, .07), both ways at once in one pass.
- **What A had wanted can be set too**, by a second fixed edit before the event is told: asked about it, the model follows the edited wish four fifths as far as the written one, and the sign turns with the event. In a retelling the same edit has only a quarter of the effect.
- **Strong edits lose facts where the asked feeling is at odds with the event** (-11 points at 12 nats against 0 where they fit; both judges), not at 5 nats and not on OLMo. An edited wish beside it does not help. Leaving the event's own words alone does.
- **A second model family:** the recipe from scratch on OLMo-2-7B moves it 1.4 times as far as its open motive at 12 nats; there the plain mean difference is as good.
- **What an edit will do can be read off the unedited model**: r = .94 over ten edits. It fails where the stories it was read from share a confound (it did once).
- Did not work: local maps or weights by context (10 % at best), the story's own donor or gradient, a guard for the other person and the facts, a wish learnt from ratings (an amplifier), choosing the cheaper of two edited texts, one vector that is a wish before the event and a feeling after it.
- Open: whether the edit holds after it is withdrawn (the test could not tell).

## 21. Changing the meaning, keeping the event (phase 4)

Can we change what an event means to a person in the story while the model still tells what happened? Hard case: the asked feeling is at odds with the event. Qwen2.5-7B, natural prose, log with every prediction and failure: [`notes/phase4.md`](notes/phase4.md); code: `phase4/`.

Confirmation with frozen criteria on 24 prose families that nothing had seen (192 stories, 4 texts each; 95 % intervals over families):

| method | moves the feeling (points of 9) | facts against the unedited text (points) | stories moved the right / wrong way |
|---|---|---|---|
| best vector edit of section 20, always seen | .83 [.69, .99] | -27.3 [-36.5, -18.8] | .86 / .04 |
| **"It made A very happy" put into the prompt once, when the first sentence is finished** | **.86 [.77, .97]** | **-5.3 [-10.4, -1.4]** | **.93 / .01** |
| the same sentence in the prompt from the start | 1.62 [1.40, 1.84] | -21.0 [-28.4, -13.8] | .98 / .01 |
| the same sentence as hidden memory entries | .49 [.39, .59] | -4.2 [-8.3, -1.0] | .82 / .06 |

- **When matters more than how.** Waiting until the event has been told saves about 5 to 6 points of facts at equal movement, for the vector, the hidden entries and the open sentence alike.
- **The best method is not a memory edit** but a plain sentence at the right moment. It costs one more pass over the prompt.
- **Near-lossless is not confirmed.** The judge that the criterion was tied to says -5.3, a second one -.7 [-2.5, 1.2], blind reading of 248 texts -.5 [-7.3, 7.7]. Much of the first judge's loss is a feeling taken for a fact.
- **The vector edit of section 20 does not carry over** to unfamiliar prose: at equal movement it loses about 10 points more facts than the open sentence from the start.
- In a task about both persons the exchanged prompt leaks a little to the other one (.14 [.07, .20]) and its gain in facts is not certain (+7.0 [-1.0, 15.1]); hidden entries do not leak (.01).
- Did not work: turning the vector down (the same loss for every point moved), the sentence read on its own, longer texts for more strength, surprise as a concept (guilt, anger and tiredness move).

## Pick up on a new machine

The recordings (39 GB, not in git) are in a private Hugging Face dataset. With `gh auth login` and `hf auth login` done:

```bash
gh repo clone leviaai/concept-shapes && cd concept-shapes
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -r requirements.txt
hf download Levia-AI/concept-shapes-data --repo-type dataset --local-dir data
( cd data && sha256sum -c SHA256SUMS --quiet && echo all files are right )
hf download Levia-AI/mistral-5-nano-saes --include 'block*/*' --include sae.py --local-dir data/sae      # for shapes.sae and shapes.nano vectors
python -m pytest -q tests
```

The Qwen models are fetched when they are first used. Nano needs [QENano-Turbo-3090](https://github.com/leviaai/QENano-Turbo-3090) set up beside this folder.

## Run it

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -r requirements.txt
python -m pytest -q tests                                  # known shapes are found, nothing is found in noise
python -m shapes.record Qwen/Qwen2.5-7B-Instruct           # states -> data/ (up to 4 GB a model, not in git)
python -m shapes.record nano                               # needs QENano-Turbo-3090 beside this folder, its server stopped
python -m shapes.survey Qwen2.5-7B-Instruct Mistral-5-Nano # section 1
python -m shapes.growth                                    # section 2, needs all five sizes
python -m shapes.steer Qwen/Qwen2.5-7B-Instruct            # sections 3 and 4
python -m shapes.follow Qwen/Qwen2.5-7B-Instruct           # section 5, with shapes.referee
python -m shapes.quality Qwen/Qwen2.5-7B-Instruct          # section 6, with shapes.senses
hf download Levia-AI/mistral-5-nano-saes --include 'block*/*' --local-dir data/sae
python -m shapes.sae                                       # section 7
python -m shapes.nano vectors                              # section 8; then start the engine with them:
( cd ../QENano-Turbo-3090 && . run/env.sh && .venv/bin/python tools/portable.py up --mode interactive --env QE_STEER_DIR=$OLDPWD/data/nano_vectors --env QE_STEER_DEFAULT=off )
python -m shapes.nano walk --scales 14 --names _b26
python -m shapes.record Qwen/Qwen2.5-7B-Instruct --packed  # section 9: 1.5B, 7B, 14B, and nano; then shapes.compare
python -m shapes.gain Qwen/Qwen2.5-7B-Instruct             # section 10
python -m shapes.surgical Qwen/Qwen2.5-7B-Instruct         # section 11
python -m shapes.bake Qwen/Qwen2.5-7B-Instruct             # section 12
python -m shapes.record nano --seed 1                      # a second order of the sentences; 2, 3, then: shapes.record mean Mistral-5-Nano Mistral-5-Nano-s1 ...
python -m shapes.confounds && python -m shapes.intensity Qwen/Qwen2.5-7B-Instruct     # section 1, rare words and strength
python -m shapes.record EleutherAI/pythia-1b               # section 2, and the other sizes; then shapes.growth pythia
python -m shapes.nano_check && python -m shapes.nano_edit  # section 13, the engine stopped
python -m shapes.texts                                     # section 14: writes and rates the sentences, engine running (they are in texts/)
python -m shapes.idea Qwen/Qwen2.5-7B-Instruct             # section 14; shapes.nano_idea for Nano, shapes.idea_free and shapes.idea_long for what is written
python -m shapes.names Qwen/Qwen2.5-7B-Instruct            # section 15, also with --swaps, also for nano; shapes.mark
python -m shapes.protect Qwen/Qwen2.5-7B-Instruct          # section 11, four protected traits; then: shapes.protect judge ...
python -m shapes.long Qwen/Qwen2.5-7B-Instruct             # section 6, long answers; then: shapes.long judge ...
python -m shapes.figures
python -m causal.halfway Qwen/Qwen2.5-7B-Instruct          # section 17; inside Nano: causal.halfway_nano
python -m causal.steps_written write Qwen/Qwen2.5-7B-Instruct && python -m causal.steps_written judge Qwen/Qwen2.5-7B-Instruct      # needs halfway; the small judge reads
python -m causal.levers Qwen/Qwen2.5-1.5B-Instruct         # the mixtures; then causal.written write and judge
```

## Limits

- The order of the values is ours. The emotion angles were written down from memory. Counted again from the table in Russell (1980) they differ by up to 12 degrees (`results/confounds.json`, `angles`); the code keeps the old ones, so that the results stay comparable.
- The method was changed once after a first look. The first measure (share of all variation) was swamped by which word it is.
- Sections 9 to 12: one run each. In section 11 the bars are the best settings on 24 validation messages; the test messages (`results/surgical_*.json`) say the same, at less even movement. 14B was steered in 8 bits.
- Nano's sentences are recorded one behind the other in shared windows, so its states carry noise from their neighbours. One order of the sentences differs from another by 0.03 (standard deviation of a readout) at the word and 0.08 behind it, and 13 and 32 % of the readouts are significant in some orders and not in others (`shapes.repeats`). Sections 1 and 7 therefore use four orders, averaged (`shapes.record nano --seed 1`, `shapes.record mean`). **Section 9 still uses one order for every model.**
- "Clean" in sections 3 to 5 looks only at the name and the city in the same sentence; section 6 adds MMLU and plain text.
- **Long answers** (`shapes/long.py`, 7B, 24 requests, 300 tokens each): no edit sends the model into loops. Always on, every answer changes, and Nano rates its English at 6.2 to 8.2 instead of 8.1; the affine fields suffer more than the vectors. Yet the concept itself often moves little: of 9 points, scenes get 0.4 to 3.5 warmer, happier or better with the vector, 0 to 1.6 with the affine field. Behind the word detector of section 6, 83 to 92 % of the answers stay the same to the letter, and for the same reason nothing is steered: the detector opens on fewer than 0.1 % of the tokens. The one-pass idea detector of section 14 does act on what the model writes.
- Nano's stories were judged by Nano. The strength was chosen on 4 other prompts.
- Settings for "never saw" were chosen on the same steps in other sentences, so those numbers are a little too good. 16 test sentences for every value.
- Sections 13 to 15 were made in one day, one run each. Sentences, letters and their ratings come from Nano, the tests are in the same style as the lessons (one sentence, a name, a city), and nobody has read all of them. Strengths were chosen by the edited model's own rating, which section 14 shows to be too kind; only the 7B retellings there were tried with more.
- Section 2, Pythia and OLMo: base models and chat models, read without a chat format; one training for every size.

## Next

1. **Longer texts.** The one-pass detector follows 300 tokens of the model's own text (section 14). Next: several hundred texts instead of 24, a conversation, and a read-and-write edit that stops when the text is where it should be.
2. **Choose strengths on written text**, read by another model, for all edits. On 7B twice the strength picked by its own rating was right.
3. **Many counterexamples.** Against none, one and two other concepts the detector opens on 40, 28 and 23 % of the silent sentences of one it never met. Where does this end with twenty?
4. **Bake the idea in**: a running mean has to be kept somewhere, in an attention head or in the engine.
5. Section 9 again with several orders of the sentences, and with second word lists that are matched for frequency.
6. Why the separate edit keeps five traits apart on 7B and not on 1.5B.
