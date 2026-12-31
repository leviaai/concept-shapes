# concept-shapes

What shape does a concept have inside a language model: a line, an arc, a ring? Does the shape change as models grow? And can a concept be moved along its shape without breaking what stands beside it?

Tests ideas of [Affine Concept Fields](https://arxiv.org/abs/2612.33654) (Wang, Xu, Hu 2026) on Qwen2.5 (0.5B to 14B) and on Mistral 5 Nano (95B, mixture of experts). It shares no code with [nano-steerlab](https://github.com/leviaai/nano-steerlab), whose steering vectors are the thing to compare with (`mean` below, built anew here).

**Early results: one run, one family of models for size and steering. Shapes were measured on Nano; steering was not.**

## 1. Shapes

![shapes](figures/shapes.png)

17 concepts, 24 sentences for every value. Can the position of a word be read from the state by a readout that was fitted **without that word**? 1 = perfectly, 0 or less = not at all. At the word, median over the middle layers:

| | Shape | Qwen 0.5B | Qwen 7B | Qwen 14B | Nano 95B |
|---|---|---|---|---|---|
| months | ring | 0.84 | 0.86 | 0.79 | 0.72 |
| hours of the clock | ring | 0.86 | 0.86 | 0.88 | 0.71 |
| weekdays | ring | 0.69 | 0.75 | 0.70 | 0.44 |
| emotions (17, angles from psychology) | ring | 0.67 | 0.66 | 0.67 | **0.74** |
| happiness | **arc**: line / bend | 0.55 / 0.65 | 0.56 / 0.60 | 0.54 / 0.61 | 0.65 / 0.53 |
| temperature | arc: line / bend | 0.53 / 0.54 | 0.60 / 0.74 | 0.56 / 0.70 | (0.41) / 0.44 |
| frequency (never ... always) | mostly bend: line / bend | (0.48) / 0.82 | (0.31) / 0.71 | (0.31) / 0.72 | 0.47 / 0.59 |
| quality (awful ... perfect) | nearly a line: line / bend | 0.76 / (0.47) | 0.68 / (0.36) | 0.68 / (0.25) | 0.74 / (0.49) |
| animals, no order (control) | nothing | (0.00) | (0.09) | (0.02) | (0.05) |

<sub>In brackets: not above shuffled orders (p >= 0.05). Not corrected for the number of concepts.</sub>

Happiness is not one direction. *Devastated* and *ecstatic* share something that *content* lacks (strength of feeling is the natural reading; how rare a word is would look the same and was not ruled out). Hue, anger, fear and certainty gave no clear shape: they have few values, so that is weak evidence against one.

## 2. Do straight concepts bend as models grow?

![growth](figures/growth.png)

Some do. Read a few tokens **behind** the word, the bend of numbers and ages grows with size, and temperature gets a line that the smallest model does not have. Quality loses some of its line. Happiness, emotions and weekdays hardly change: their shape is there at 0.5B. At the word itself the changes are small.

Five models of one family, one training each: a pattern to test on another family, not a law. Nano has another design and training, so its difference cannot be put down to size.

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
- **The affine field is the more surgical edit.** It can be applied to every token without being told where the concept stands, and mostly leaves the rest alone. On 1.5B: 64 to 100, against 0 to 68 for the vector.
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

## Run it

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 && uv pip install -r requirements.txt
python -m pytest -q tests                                  # known shapes are found, nothing is found in noise
python -m shapes.record Qwen/Qwen2.5-7B-Instruct           # states -> data/ (up to 4 GB a model, not in git)
python -m shapes.record nano                               # needs QENano-Turbo-3090 beside this folder, its server stopped
python -m shapes.survey Qwen2.5-7B-Instruct Mistral-5-Nano # section 1
python -m shapes.growth                                    # section 2, needs all five sizes
python -m shapes.steer Qwen/Qwen2.5-7B-Instruct            # sections 3 and 4; about 25 minutes on an RTX 3090
python -m shapes.figures
```

| File | Holds |
|---|---|
| `shapes/concepts.py` | the concepts, their order or angles, the sentences |
| `shapes/geometry.py` | the shape test |
| `shapes/fields.py`, `shapes/lens.py` | the edits |
| `results/` | every number, by layer |

## Limits

- The order of the values is ours. The emotion angles follow Russell (1980), written down from memory and rounded: check them before citing.
- The method was changed once after a first look. The first measure (share of all variation) was swamped by which word it is.
- Nano's sentences were recorded one behind the other in shared windows, so its states carry more noise, above all behind the word.
- "Damage" is only the name and the city in the same sentence. Fluency, knowledge and long answers were not tested.
- Settings for "never saw" were chosen on the same steps in other sentences, so those numbers are a little too good. 16 test sentences for every value.

## Next

1. An edit that uses the shape: read the position, move along the fitted arc or ring, leave the rest. Judge it only on steps it never saw.
2. A second family of models, to see whether the bending with size holds.
3. Surgical tests inside one concept: change the emotion and keep its strength.
4. Nano: `QENano-Turbo-3090` adds at most one vector for each token, so an affine edit needs a change in the engine. Worth it once 1 works.
