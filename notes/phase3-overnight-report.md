# Steering as reweighting: technical report of the night of 2027-01-02

(being written; the log with predictions is `phase3-overnight.md`)

## 1. Frame

c: a context. P(y|c): what the unedited model writes. f(y): a rating of the text (here: how happy is A, 0 to 9, by an independent judge). d: a change of memory entries of the prompt. Q_d(y|c): what the edited model writes. s(y) = grad_d log Q_d(y|c) at d = 0.

**1.1 What "lossless" can mean.** Among all distributions with a given mean of f, the one nearest to P in KL is Q*(y) = P(y) exp(lam f(y)) / Z. It has one property that matters here: Q*(y | f) = P(y | f). It changes how often a rating comes up and nothing else. Whatever depends on f in the model's own writing (a sigh, "fortunately", a shorter sentence) moves with it, exactly as far as it does in the model's own texts. So the question "which side effects are necessary?" has an answer that needs no list of protected things: those that P itself ties to f. For any edit,

    KL(Q || P) = KL(Q_f || P_f) + E_Q KL( Q(.|f) || P(.|f) ):   necessary + collateral.

**1.2 Protected ratings.** With E h held fixed for a protected rating h, the solution is the tilt by lam f + mu h. To first order mu = - lam Cov(f, h) / Var(h): the tilt by the RESIDUAL of f after h. An edit for "f moves, h does not" is therefore the edit for a residual rating, and costs no new gradient.

**1.3 First order.** E_Qd f - E_P f = <d, g>, g = Cov_P(f, s).  KL(Q_d || P) = d'Fd / 2, F = E_P s s'. So
- the cheapest edit for a movement is d* ~ F^-1 g, the regression of f on s: the metric of the brief, G(h), induced by future behaviour and measured, not assumed;
- **speed limit**: |movement| <= sd(f) sqrt(2 KL). Efficiency e(d) = movement / (sd(f) sqrt(2 KL)) = corr_P(f, <s, d>), a number between 0 and 1 that can be read from the unedited model's texts alone, before anything is steered;
- a story whose own texts do not vary in f cannot be moved by a small edit;
- two edits with a small cosine act alike when their components along g, in the metric F, are alike;
- s does not know f. One set of gradients serves every concept that can be rated.

**1.4 Units.** g is a covector: "the direction of the gradient" means nothing without a metric. In raw units nearly all of it lies in layer 0, where entries are small. Two metrics have a meaning: F (what a change does to the writing) and the natural variation of entries between contexts (what a change looks like to the model). The estimate uses F with a ridge in the units of the second.

**1.5 Averaging donors.** d_i = shared + own_i, own_i unrelated to g and to each other. Then exact, random and mean donor move the writing alike; the cost of the single donor carries |own|^2_F, the mean does not.

**1.6 Three ways to approach Q\*.** (a) Choose: write n texts, keep one with chance ~ exp(lam f). Exact in the limit, touches nothing, costs n texts and a rating at run time. (b) Edit: one pass, no rating, but only the part of the tilt that lies along <s, d> is reached (efficiency e), the rest is collateral. (c) Edit and mend: write under the edit, weigh by (P/Q) exp(lam f). Exact in the limit like (a), and needs fewer texts as far as the edit leans the right way.

## 2. Rulers

| ruler | what it is | role |
|---|---|---|
| OLMo-2-7B | rates the written text only: feeling of A, of B (0 to 9), facts of A and B | main judge, as in phase 3 |
| human word ratings | mean valence (Warriner 2013) of the words in the clauses about A | no model at all; weak for one text (r = .20 with the judge inside a story), good for stories (r = .74) |
| Qwen2.5-7B as reader | sees only the text | second judge |
| nats | exact KL(edited \|\| unedited) of every written token | price; sorted by clause it also shows whom an edit concerns |

Yardstick in every table: the open motive, a sentence in the text that says what A wanted. Share = swing of an edit / swing of the open motive.

## 3. What the slopes say (N3, N13 to N16)

3,072 texts of the unedited 7B on 192 stories (24 families), each rated by OLMo; for each the gradient of its log-chance at every prompt token's keys and values, by kind of token (14 kinds × 56 parts × 512). Everything below is measured inside stories and on families left out of any fit. Nothing was edited for it.

**3.1 The whole slope turns with every story.** Rated gradients of two texts of one story have inner product .0026, of two families .0001: cosine about .04. A context kernel (edits weighed by likeness of contexts) gains 10 %, under the limit set before. There are no "local maps" to route between.

**3.2 Most of the memory is geometry without consequence.** Correlation of the rating with the slope along an edit = the edit's efficiency:

| edit, same tokens | numbers a token kind | efficiency |
|---|---|---|
| mean donor, all (the block of Y11, made general) | 28,672 | .09 |
| its keys alone | 14,336 | −.06 |
| its values alone | 14,336 | .15 |
| one weight a head (224 weights) | 28,672 | .21 |
| **one value head, v18.1** | **128** | **.17** |
| five value heads, one vector each, mean donor | 640 | .21 (heads chosen on the same texts) |
| full regression | 28,672 | .18 to .23 |
| the story's own donor | 28,672 | .08 |
| the story's own gradient of "A is glad about it" | 28,672 | .02 to .04 (positive control failed, see log) |

**3.3 A narrow channel.** For five different ratings the best heads are the same few value heads in layers 14 to 21. Concepts are directions inside them. In these heads, and only there, the direction of the donors (what differs in memory when A wanted it) agrees with the direction found from the writing alone: cosine .47 (v18.1), .56 (v19.3), .42, .42, .27; chance ±.09; .01 to .03 over all numbers.

**3.4 Place says who, vector says what.** One vector on a single token of A's (the outcome's full stop) has .17, on any of A's other tokens .12 to .16, on B's tokens .03 to .07. Places do not add up.

**3.5 The ceiling for one edit for all.** The share of a rating's variance inside stories that *any* one change of these entries could reach can be estimated without finding the change, by the variance components used for heritability (REML; slopes as genes, ratings as the trait). Values: .171 (se .033) shared by all stories, .115 (.064) of the family, .000 (.068) of the story itself; shuffled ratings .003. Ceiling sqrt(.171) = .41. The likelihood prefers values over values and keys (310 against 298) and one vector a head for all of A's words over one a kind of word (322). So: there is nothing to gain from edits made for a single story, and fits on 3,000 texts (.20 to .25) are about half way to what one fixed edit could do.

**3.6 Rulers inside stories.** Judge and second judge .395, judge and human word ratings .191, second judge and words .105. No single hidden feeling explains all three: an edit fitted to the words foretells words at .26 and the judge at .17. Word ratings have a colour of their own. They are therefore kept out of every later fit and serve as the ruler no edit was made for.

## 4. Edits at equal price, in writing (N4)

64 stories of 16 unseen families, sentences never fitted with, 4 texts an arm. Table in the log. In short:
- seven ways to make an edit, from 128 to 143,360 numbers, end at an efficiency of .19 to .26; keys alone do nothing; an exact transplant (.06) pays for what belongs to its own story;
- the efficiency foretold from unedited texts alone agrees with the one found in the writing, r = .94 over ten arms (six different edits);
- values keep their efficiency from 3 to 12 nats, a block with keys falls behind;
- **five value heads with one vector each, at 12 nats: 1.28 points [1.02, 1.57], 1.6 times the open motive, 98 % of the stories the right way**, facts 89 to 93 % right (unedited 92 %), B moved by .11 to .15;
- 53 to 71 % of an edit's nats fall on three written tokens of a text: the writing is changed at a few forks.

## 5. Reading in the same heads (N19, trace)

The clean memory projected on the edit's own vector, averaged over the five heads, foretells how happy the unedited model will write A: .82 over stories; at B's words it foretells **B's** feeling (.74) and not A's (-.04), though it was found from changes of A alone. So the vector is a dial at whomever the words speak of. A detector that reads the finished memory before a late edit is blind to the edit by construction: nothing in the prompt is computed again.

## 6. Mediation (N20)

Natural entries of the story that says the motive, put into these five heads only, bring .37 [.12, .74] of what all 224 heads bring, for a fifth of the nats; five other value heads of the same layers .04; everything but the five .40.

## 7. What is changed: a feeling, not a wish (N6b, N6c, N24)

**7.1 A test that mood cannot pass.** Take stories in which the event happens and stories in which it does not. A changed mood moves the writing the same way in both. A changed wish moves it in opposite ways. Half the difference is called the part that *turns*.

**7.2 The feeling edit fails it.** Asked "Did A want it?", the open motive turns the answer by .68 [.52, .85], the five-head edit at 12 nats by .02 [-.03, .08]; it raises every answer a little (.18), like the sentence "A was in the best of moods". It does change what A says about the outcome ("Is this what you wanted?": .51 against .39 under the open motive), because content people say yes. First written down as changed interpretation, then cut down to this.

**7.3 Why: two directions at right angles.** Donors behind the outcome carry a feeling part (.15 of their squared length in the five heads) and a wish part (.08), cosine .07. Averaging "better - worse" over both outcomes keeps the first and cancels the second.

**7.4 An edit of the wish, before the outcome, passes it.** Mean of "had wanted - had not wanted" over 192 other stories, put on the full stop of a neutral sentence and the bridge behind it, added while the prompt is read, at 12 nats: turns .30 [.10, .53], mood .12 [-.04, .29], a third of the open motive (.93), three quarters of the exact transplant at the same places (.40). One token alone: .25 [.10, .45].

**7.5 The model then remembers another wish.** Asked "Did A want it?", it moves by .58 [.36, .80] under the edit of that one full stop, .76 of the open motive's .76 [.58, .92]; the feeling edits and a plain mood move the same answer by .18 to .36 only. This answer alone proves no wish: the plain feeling vector at the same place moves it by .44 to .51 (N25w). What separates the two is the consequence. Where the event does not happen, the wish edit leaves A no happier (-.18 [-.47, .05]), the feeling vector does (1.11 [.87, 1.35]).

**7.6 Who draws the conclusion.** The same wish edit, written into the finished memory so that only the writer reads it, turns by .05 [-.10, .22] instead of .30. The turning is made while the words of the outcome read the edited full stop.

**7.7 A fit that failed, and its cause.** Fitted to ratings with the sign of the event, families left out, an edit read by the writer was foretold an efficiency of .19 to .21. In writing it turned by .10 to .32, none clear of zero. In the fitting stories the events that happen are pleasant in 23 of 24 families; the fit had found an amplifier (swing against the story's own level: r = .7, slope .8 to 1.0), and leaving out families cannot show a confound that all families share. With level taken out, the forecast for a wish read by the writer is .05 to .06.

**7.8 It saturates.** At 35 nats the wish edit turns by .46 [.17, .76], half of the open motive, and facts fall from .906 to .865; at 70 nats, the price of the written motive, it turns less (.31), moves the mood more (.59), and facts are at .80. The linear law holds for feeling edits up to 12 nats and for this edit up to about 35.

## 8. Both at once (N28)

The wish edit before the outcome and the feeling edit behind it, in step with the event, 64 dev stories x 6 texts:

| | retelling: swing | "Did A want it?" turns | "Is this what you wanted?" | facts right | nats |
|---|---|---|---|---|---|
| open motive | .91 | .70 | .41 | .936 | 67 |
| wish alone | .29 | .54 | .20 | .889 | 13 |
| feeling alone | 1.03 | .09 | 1.00 | .913 | 5 |
| **both, fitting** | **1.14** | **.65** | .95 | .868 | 19 |
| both, at odds | .74 | -.42 | .67 | .884 | 16 |

Two fixed vector fields, averaged from other stories without any rating, reach what the written motive does on all three rulers, for 19 nats instead of 67. The price is 7 points of facts. A wish that fits the feeling gives .40 [.16, .64] more than one that contradicts it. That it would also save the facts was the idea behind it, and is refuted: the losses add up, and most of them are the wish edit's.

## 9. Against ordinary steering (N22)

At equal nats, 64 dev stories x 4 texts. Ordinary steering: the mean difference of states, added at every written token, best of layers 12, 16, 20.

| at 12 nats | A | other person | facts right |
|---|---|---|---|
| five heads' memory | 1.22 [.99, 1.45] | .05 [-.04, .12] | .885 |
| push, layer 20 | .86 [.71, 1.02] | .39 [.22, .57] | .936 |
| (no edit) | | | .934 |

The edit knows whom it is about; the push does not. The push leaves the facts alone; the edit does not quite.

## 10. Unrelated work (N32)

Ten easy questions asked behind the edited story (sums, facts, a translation, a line of code), edits at the strength that costs 12 nats on a retelling. Right answers stay at 99.5 to 99.7 % (no edit 99.6). 95 % of the answers are the same to the letter under the edit, 74 % under ordinary steering, 90 % when one neutral sentence of the story is another one. Cost here: .007 nats, ordinary steering .73. An edit of memory is paid only where that memory is read.

## 11. Where the facts get lost (N33)

The same five vectors on different words of A's, 64 dev stories x 6. On the words that state the event the edit moves most (1.53) and costs .065 of the facts for a point of movement; on the sentence behind them .017 [.000, .035]. "Good for A" written onto the event is read as news about the event; written behind it, as a feeling. Nearly all of the loss is one case: the event happened and A is made unhappy. Two tokens (the full stops behind the event and behind the next sentence) are enough for 1.5 points.

## 12. Natural prose (N10, first half)

Eight pieces of free prose x 8 arrangements x 6 retellings, 4 nats. Five heads: 1.04 [.82, 1.27] with the places found by a rule (the last two sentences that name the person), .97 with tagged places; other person .01 and .06; facts 70 to 72 % (unedited 73 %). On the other person's sentences the same edit moves that person (.55) and hardly the first (.12).

## 13. Two people, two dials (run "who")

8 nats each, 64 dev stories x 4. On A's words: A 1.14, B -.01 [-.14, .09]. On B's words: B 1.01, A .07 [-.03, .18]. One up and the other down in the same pass: .93 and -.90. The vectors were found from changes of the first person alone.

## 14. Other concepts (N7, N7r)

A stated sentence moves its own rating for surprise, strength of feeling, anger, guilt and tiredness (1.7 to 7.5 spreads). Edits in the feeling's five heads at 3 nats: fitted to ratings they move their own rating by about one spread (happy 1.46, surprise 1.40 with anger 1.30 dragged along, strength .97); averaged from donors only strength (.92) and anger (.56) move their own most; surprise (.04), guilt and tiredness do not. The five heads are the feeling's, not a general dial. Heads found for each concept by itself: N35 (see the log).

## 15. Aiming (N19)

Strength set per story from the reading of its clean memory (r = .81 with the level then written). Targets 3, 4, 5 reached at 3.14, 4.07, 4.70 on average; mean distance of a story from its target .64, .52, .42. One strength for all does as well at 3 and 5 (.68, .40) and worse only at 4 (.70). Cost 15 to 21 nats, facts 81 to 86 % against 93 %.

## 16. Last confirmation: 40 families no fit, choice or look had touched

Edits, prices and tolerances were fixed before any of it was written (01:32 UTC; placement and the recipe added at 04:40 and 05:04, before the first run). 80 stories, one telling a family and event. Judge OLMo-2-7B. Intervals by family.

### 16.1 Retelling (fin1, first seed, 4 texts; both seeds together: 16.5)

| arm | swing of A | other person (90 %) | facts right (unedited .897) | nats |
|---|---|---|---|---|
| open motive | 1.06 [.77, 1.36] | -.07 [-.14, .00] | .884 | 75 |
| recipe, 16 heads @5 (no ratings) | .87 [.70, 1.06] | -.02 [-.10, .05] | .877 | 5 |
| recipe @12 | 1.49 [1.25, 1.75] | -.03 | .816 | 12 |
| channel @5 | .82 [.66, .99] | .02 | .869 | 5 |
| channel @12 | 1.32 [1.10, 1.54] | .06 | .845 | 11 |
| mean difference (Y11's block) @5 | .77 [.61, .94] | -.02 | .864 | 7 |
| ordinary steering, layer 20, @5 | .49 [.37, .62] | .29 [.19, .39] | .894 | 5 |
| ordinary steering @12 | .80 [.65, .96] | .38 [.26, .51] | .883 | 11 |
| exact transplant | .45 | .04 | .887 | 7 |
| the feeling said in the text | 2.98 [2.69, 3.27] | .00 | .880 | 34 |

### 16.2 Only the sentence behind the event (fin33, 8 texts)

.92 [.76, 1.10] at 9 nats, facts .885 (open motive .884), other person .08 [-.01, .18].

### 16.3 A wish (fin28w, "Had A wanted it?", 6 answers)

One fixed vector per head before the event, 12 nats, from donors. The answer turns with the event by .77 [.62, .95] (open motive .95), with .07 that does not turn. Share .82 [.64, 1.03]. The feeling edit: .10. In a retelling (fin28) the wish edit gives .31 [.18, .45] against 1.16, with a mood of .37 beside it. Wish and feeling together: 1.16 [1.00, 1.33] = the open motive, 22 nats, facts .866 against .887.

### 16.4 Where facts are lost

Strong edits on Qwen lose facts mainly where the asked feeling is at odds with the event, by both judges. Against unedited texts of the same stories: channel @12 fitting +.3 [-3.4, 4.1] points, at odds -10.6 [-16.3, -5.9] (second judge +.6, -5.9 [-10.9, -1.3]); recipe @12 +.9 and -17.2 (second judge .0, -12.8 [-17.8, -8.1]). The second seed, foretold: +3.1 and -10.0 for the channel. At 5 nats the split is small, and the edit weighed by heads does not show it. A written motive does not lose facts there; an edited wish beside the feeling edit does not help (-6.9 against -4.5 without it).

Not general: OLMo-2-7B as the writer does not show it (+2.0 [-5.9, 10.2]). And **a plain sentence "A was glad about it" loses facts there by the first judge only** (difference -7.8 [-13.4, -2.8]; second judge -1.6 [-5.9, 3.1]), so the explanation first written here, that the writer bends the event to the feeling whatever brings the feeling about, is withdrawn. The cost in nats does not see the loss (N36).

### 16.5 Both seeds together (fin1 + fin2, 80 stories x 8 texts)

| arm @5 nats | swing | share | other person (90 %) | facts against open motive, points (90 % low end) | against unedited | passes |
|---|---|---|---|---|---|---|
| weighed by head (224 weights from ratings) | .94 [.78, 1.12] | .89 | .04 [-.02, .10] | -.3 (-2.9) | -1.1 [-3.3, 1.0] | other, facts, share |
| recipe, 16 heads (no ratings) | .89 [.73, 1.06] | .84 | -.03 [-.09, .03] | -.9 (-3.8) | -1.6 [-3.6, .1] | other, share |
| channel, mean | .84 [.70, .99] | .79 | .09 [.01, .16] | -1.3 (-4.7) | -2.1 [-4.8, .3] | none |
| mean difference (Y11's block) | .80 [.65, .96] | .76 | .00 [-.06, .06] | -1.3 (-4.5) | -2.1 [-4.4, -.1] | other |
| ordinary steering, layer 20 | .49 [.39, .59] | .46 | .29 [.20, .37] | +1.3 (-1.9) | +.5 [-1.4, 2.3] | facts |

Tolerances of 01:32 UTC: other person's 90 % interval inside .15, facts at most 3 points under the open motive (low end), share at least .8. At 12 nats no edit of memory keeps the facts. One of ten edited arms passes, by a tenth of a point: repeated on the same families told anew (16.6).

The original Y11 edits on the same families, with the one sentence behind the event they were made for (finy): clean x2 .34 (share .30), facts -4.2 (-8.3) against the open motive; late x4 .68 (share .60), facts -4.8 (-9.1), other person clean in both.

Second judge (Qwen2.5-7B as reader, fin1): shares .94 (weighed), .84 (recipe), .76 (channel), .68 (mean difference), .32 (ordinary steering) at 5 nats: the order holds. It sees the other person move a little the opposite way (recipe -.29, weighed -.08) but also under the open motive (-.23) and under a plain sentence about A (-.81); words about the other person do not move under any edit of memory (.04 to .08, both seeds), and do under ordinary steering (.31, .49). Read as a contrast made by that judge.

### 16.6 The repeat (fin3: same families, new names, neighbours and sentences; 80 stories x 8)

Weighed by head @5: share 1.00 [.78, 1.28], other person .00 [-.08, .08], facts -.4 points against the open motive, low end -3.9: **misses**. Recipe @5: share 1.04, other person -.06, facts -3.0 (-7.3). Ordinary steering @5: share .43, other person .29.

All three runs (160 stories; joined afterwards): weighed edit share .94 [.74, 1.22], other person .02 [-.04, .07], facts against the open motive -.4 (low end -3.1), against the unedited text -.7 [-2.3, .9]; recipe share .94, other person -.04 [-.10, .01], facts against unedited -2.3 [-4.1, -.6].

Second judge on fin3: weighed share .91 [.73, 1.15], facts against unedited -.1 [-2.3, 2.1]; recipe 1.02, -3.6 [-6.1, -1.3]; other person -.30 and -.45, under the open motive -.24.

**By the tolerances set beforehand the edit is not shown to be near-lossless**; it misses by a tenth of a point over everything. Against the unedited text, a reference not chosen beforehand, its loss of facts is bounded at 2.3 points.

### 16.7 Natural prose, second half (finp: 8 other pieces x 8 arrangements x 6)

Recipe @4: 1.22 [1.00, 1.48], other person .05, **facts -8.7 points [-12.2, -5.3]** against unedited (.779), 7.5 nats. Channel @4: 1.18, -6.9. Recipe @12 with the places found by rule (two sentences): 1.56 [1.23, 1.95], other person -.02, facts -8.9. On the other person's sentences: that person 1.02, the first .02, facts -1.3. The movement and the choice of person carry over to prose, the small loss of facts does not.

## 17. The recipe, and when it fails (N34, N35)

Donors: 192 bank stories with the open motive in its better and its worse form, two forward passes each. In each value head the mean donor; the 16 heads in which donors of different families agree most (mean inner product between families over mean square); each head's vector in units of the donors' own size there. No rating, no gradient, no written text. On Qwen it picks 16 heads in layers 16 to 26 (four of the five of the channel are among them) and does as well as the channel (16.1, 16.5).

It fails where the donors are one sentence in the same words everywhere: for surprise, strength, anger, guilt and tiredness (one sentence pair each) agreement is highest in layers 1 to 5 (.76 to .90), the trace of the words, and no sensible price exists. The feeling's donors say the same in 24 wordings; there agreement is lower (.38 to .53) and sits in the middle layers. Different wordings are what makes agreement mean meaning.

Whether a donor edit will work can be read beforehand from unedited texts and their ratings: strength of feeling r = .15 (moved .92 spreads), surprise r = .03 (moved .04).

## 18. What the evidence does not show

- **Near-lossless**: not shown. By the tolerances set beforehand one edit passed once and missed once by a hair; on natural prose facts fall by 7 to 9 points.
- **Persistence after withdrawal**: unknown. The open motive itself hardly shows in the free scenes used (N8).
- **Behaviour**: a vote moves by .23 even under the written motive, under the gate set (.40). Only what is SAID about a feeling or a wish is shown to change.
- **The judge**: OLMo-2-7B, with Qwen2.5-7B as the second and word ratings as the third. No human read more than samples. The second judge sees the other person move slightly the opposite way, as it does under a plain sentence about A.
- **Dependence**: the vectors, the prices and the ratings come from stories of one frame (24 bank families); 16 development, 40 last families and 16 pieces of prose were new. All in English, one temperature (.7), retellings of 80 tokens.
- **Many looks**: on development stories about forty edits were compared; the confirmation has ten edited arms and no correction for that number.
- **The split by fit and clash** was found after looking (first at one cell on development, then on the first seed) and foretold only for the second seed.

## 19. Directions to leave

Local maps and weights by context for this task (at best 10 % more); the story's own donor or own gradient; guards against the other person or the facts inside the edit; a wish learnt from ratings; keys; single strengths above 5 nats; choosing the cheaper of two edited texts; KL alone as the measure of damage; one vector for two places.

## 20. A second model family (N37)

OLMo-2-7B as the writer, the recipe from scratch (64 of its 1024 value heads, layers 14 to 31), judge Qwen2.5-7B, 64 development stories x 4. At 12 nats 3.66 [3.11, 4.20] = 1.42 of its open motive (2.57), facts -.6 points [-4.7, 3.5] against unedited; at 4 nats 1.91 (.74), facts +1.6. The plain mean difference does as well (.87 at 4, 1.37 at 12), so choosing heads brings nothing there. Other person by this judge -.2 to -.5, as under the open motive (-.51); by words .03. Qwen2.5-3B, same recipe (16 heads, layers 21 to 35): 1.20 [.99, 1.43] at 12 nats against .46 under its open motive, with the other person at .17 and facts at .707 (unedited .812): as movable, less selective.

## 21. How the time was used

00:16:30 to about 08:50 UTC. 100 jobs one after the other on the card from 00:19 to 08:46, 506 minutes, no gap over 20 seconds between jobs; about 208,000 texts kept on disk. Beside them on the CPU: slopes and forecasts from unedited texts, choice of heads by agreement, the instory bound, resampling as a baseline, the split by fit and clash, cost against lost facts, all tables and tests (166 tests pass).

Time lost: withdrawal run out of memory (2 min), yardstick of other concepts out of memory (4), OLMo-7B twice (5), concept recipe void (6), one job with a wrong time estimate stopped early (N32, two of five batches kept). Jobs that fail inside end with code 0 in the queue's log, so failures were found by reading outputs.

Not finished: other concepts with donors in many wordings; withdrawal in a scene where the written motive shows; edit-and-mend (N12); a measure of behaviour.
