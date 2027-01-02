# Phase 3, the night of 2027-01-02: log

Start 2027-01-02 00:16:30 UTC, deadline 09:16:30 UTC. One RTX 3090 (24 GB), 192 CPU cores, 30 GB of disk free. From `4e82527`. Subject Qwen2.5-7B-Instruct, judge OLMo-2-7B-Instruct unless said otherwise. Code `phase3/night/`, numbers `results/phase3/<model>/night/`, texts `data/phase3/<model>/night/` (never in git). Every prediction is written before its run and not edited afterwards. Short state for whoever takes over: `notes/phase3-overnight-status.md`.

## Story sets

- **bank**: families 0 to 23 of `phase3/motives.py`. Everything is fitted or averaged here.
- **dev**: families 24 to 39. Already read in Y10 to Y12b: good for choosing, not for claims.
- **final**: new families, written tonight before anything is read on them, run once.

## Predictions and decisions

### N1. Which task shows a wish in what a person DOES? (00:19 UTC, before the run)

Y12 and Y12b failed already for the motive that stands openly in the text. Six other tasks, the open motive only, on the bank families: two forms (reverse or confirm), one line to those who decided, a message to a friend, celebrate or complain, "a year later A can decide", "is this what you wanted?". Score: chance that A welcomes the outcome minus chance that A opposes it, by OLMo. Gate as proposed: the open motive moves I by .40 on the scale from -1 to 1 (20 % of it), interval off zero.
Prediction: "is this what you wanted" and "a year later" pass (I over .5), forms .4, line .3, friend .4, celebrate .2.

### N2. What one text per story could not show (00:22 UTC, before the run)

Y11 wrote one text per story and arm. Two questions on dev stories (64, 8 texts each): (a) how much of the "13 % wrong way" and of "only 14 of 120 in both directions" is the draw of a single text? (b) does it matter how the block is written: on top of clean entries (Y11), added in the pass, or **late**, when the whole prompt has been read and only the memory is changed? Also the one-layer vector at x8, so that it can be compared at equal written effect, and the cost in nats of every arm against the unedited model.
Predictions: wrong way falls to 5 % or less of the stories; both ways by more than .25 points in 45 %. Late x2 gives half of clean x2 (the task tokens cannot read it), late x4 about as much as clean x2. One layer x8 gives .8 points, but at twice the nats of the block and with worse facts.

### N3. Causal geometry from the writing itself (written 00:26 UTC, before any of it was run)

Frame. Let P(y|c) be what the unedited model writes in context c, f(y) the judged feeling of A, d an edit of memory entries, Q_d what the edited model writes. To first order in d

    E_Qd[f] - E_P[f]  =  < d, g >,   g = Cov_P( f(y), s(y) ),   s(y) = grad_d log P_d(y) at d = 0
    KL(Q_d || P)      =  1/2 d' F d,  F = E_P[ s s' ]

so the edit that buys a shift of the WRITING at the least change of everything that is written is d* ~ F^-1 g. This is the brief's G(h) with the metric induced by future behaviour, and it can be measured: 192 x 16 texts of the unedited model, one judge question, one backward pass a text. No donor pairs, no probe. F^-1 g is also the regression of f on s, so its held-out fit can be tested before anything is steered.
What it would explain: (1) a story can only move as far as its own texts already vary (Cov = 0 if f is constant): "stories that do not respond" should be those with a small spread of f in the unedited texts; (2) two differences with a low cosine can have the same effect, because only the part along g counts; (3) where g is large over the tokens of the prompt is where an edit can work: a map of places without labels.
Phase 3 found KL to the old model useless as the single objective (the other word itself costs 22 times the least nats). Here it is only the price; the target stays the judged writing, and the natural counterfactual stays the yardstick.
Predictions: (1) Spearman between a story's spread and its response to the Y11 block >= .4. (2) the mean-difference block of Y11 has a cosine < .1 with g but a clearly positive < d, g >. (3) |g| is highest at the full stop behind the outcome and the aftermath of A, low at B and at the head; the task tokens carry a part of it. (4) at the same nats d* moves new families at least 1.5 times as far as the mean difference. (4) failing would say that the mean difference is already as good as this metric can make it.

## Results

**N1** (read 00:36 UTC). 96 bank stories, one text each, open motive only; I on the scale -1 to 1: "is this what you wanted?" **.56 [.41, .72]** (passes), two forms .34 [.11, .55], evening .35 [.15, .56], one line .29 [.14, .43], message to a friend .24 [.14, .34], a year later -.11 [-.28, .05] (void). Control at most .13. Right: one of six passes the gate strictly, two come close. The wish moves the answers almost only when the thing HAPPENS (.44 to 1.08) and hardly when it does not (-.04 to -.21): a 7B writer takes every refusal as bad, whatever A wanted. In the texts "it" often refers to the other person's event. So: clearer wording (what was decided about {A}), a vote as a fourth task, six texts a story (N6a).

Technical: the first fast judge ran out of memory (13 GB of memory entries); replaced by one sequence a text, in which the questions cannot see each other (exact on a small model). A dry run of the whole chain on Qwen 0.5B with made-up ratings found four mistakes before they cost card time. One of them matters for the mathematics: in raw units the gradient lies almost wholly in layer 0, whose entries are small. A Euclidean gradient depends on the units, so everything is now counted in units of natural variation between contexts.

### N4. A prediction from a toy model (simulated on the processor; written 00:44 UTC, before its test)

Donor differences d_i = shared part + own part, the own parts unrelated to each other and to what moves the writing. With a cosine of .16 between donors (Y9 found .16) the toy model gives: exact, random and mean donor move the writing equally far (Y9: .25, .18, .24), but the mean needs (.56/.15)^2 = 14 times fewer nats for the same movement, because the own parts cost and do nothing. So averaging is not a loss to be repaired by local geometry; it is what makes an edit clean. Test: exact transplant and mean difference at the same tokens, movement and nats of both. Prediction: nats of the exact transplant at least 4 times those of the mean at equal movement. Found otherwise: the toy model is wrong, and the own parts do something.

**N2** (read 00:45 UTC). 64 dev stories x 8 texts an arm. Share = part of the open motive's swing (1.01 [.68, 1.34] points, 69 / 66 nats). No edit: facts of A right 90 %.

| arm | swing, points | share | up / down | stories right / wrong / both ways (> .25) | other person | facts right / wrong | nats + / - |
|---|---|---|---|---|---|---|---|
| open motive | 1.01 [.68, 1.34] | 1 | .40 / .61 | 75 / 5 / 31 % | -.04 | 91 / 6 % | 69 / 66 |
| block x2 on clean entries (Y11) | .44 [.25, .69] | .44 [.28, .60] | .19 / .25 | 56 / 0 / 11 % | -.04 | 90 / 7 % | 1.1 / 1.8 |
| block x2 added in the pass | .38 [.21, .60] | .37 | .17 / .21 | 50 / 5 / 14 % | .03 | 91 / 6 % | .9 / 1.5 |
| block x2 late | .30 [.14, .51] | .30 | .15 / .15 | 45 / 6 / 6 % | -.08 | 90 / 6 % | .8 / 1.5 |
| **block x4 late** | **.76 [.49, 1.08]** | **.75 [.52, 1.03]** | .29 / .47 | **73 / 0 / 16 %** | -.11 | 89 / 8 % | 2.7 / 6.4 |
| one layer x4 | .35 [.16, .61] | .35 | .12 / .24 | 44 / 3 / 8 % | -.03 | 89 / 8 % | .8 / 1.5 |
| one layer x8 | .52 [.31, .83] | .52 | .20 / .32 | 62 / 2 / 12 % | .03 | 91 / 7 % | 2.2 / 5.2 |
| another neutral sentence | -.05, absolute .29 | | | | absolute .20 | 91 / 7 % | 42 |

- **Wrong way was mostly the draw.** With one text the block x2 goes wrong in 11 % of the stories, with eight in 0 % (right as predicted: 5 % or less). Differences between stories that are not noise remain large (sd .49 to .66 points, reliability .77 to .86): some stories respond four times as much as others.
- **Both ways stays rare** (11 to 16 %; 45 % predicted: wrong). But the open motive itself manages it in only 31 %. The texts of one story hardly vary: sd .45 points inside a story against .94 between stories; in 30 % of the stories less than .3.
- **Late works**: a finished memory can be changed without reading the prompt again. Less at x2 (.30 against .44), but x4 gives .76 at the same or less cost for its movement. I had predicted x4 late = x2 clean (it is more).
- **KV against one layer at equal cost**: .76 at 2.7 / 6.4 nats against .52 at 2.2 / 5.2. About 1.3 times better for its price, not a different kind of thing. My prediction for the vector (.8 points at twice the nats, worse facts) was wrong.
- Cost: the edits change what is written by 1 to 6 nats a text, another irrelevant sentence by 42, because its content is retold. By this measure every edit here is far below the natural wobble.
- The draw of Y11 (shares .57, .59) was lucky or its stories differed: .44 here with eight texts a story.

**N2, second reading: a speed limit** (00:49 UTC; explored after the fact on N2, to be tested on N4). For a small edit Cauchy and Schwarz give |movement of E f| <= sd(f) sqrt(2 KL), with equality only when the edit reweights the model's own texts by f and does nothing else. Efficiency = movement / (sd(f) sqrt(2 nats)); it equals the correlation between f and the slope of the log-chance along the edit.

| arm | up: points, nats, efficiency | down: points, nats, efficiency |
|---|---|---|
| block x2, clean entries | .19, 1.1, .24 [.16, .31] | .25, 1.8, .24 [.12, .37] |
| block x2, late | .15, .8, .22 [.14, .29] | .15, 1.5, .16 [.04, .27] |
| block x4, late | .29, 2.7, **.23** [.15, .29] | .47, 6.4, **.24** [.15, .34] |
| one layer x4 | .12, .8, .16 [.06, .27] | .24, 1.5, .25 [.12, .38] |
| one layer x8 | .20, 2.2, .18 [.10, .25] | .32, 5.2, .18 [.09, .30] |
| open motive | .40, 69, .06 [.04, .09] | .61, 66, .10 [.06, .14] |

- The block has one efficiency, .23, at both strengths and in both directions. **"Weak up, strong down" is no property of feelings: the same strength costs more nats downwards.** At equal nats the asymmetry is gone.
- The edit therefore spends (1/.23)^2 = 19 times the least nats for its movement. There is room: an edit of efficiency .5 would move twice as far at the same cost.
- The sd includes the judge's own noise, so the true efficiencies are somewhat higher.
- Falsifiable: efficiency measured on UNEDITED texts alone (correlation of f with the slope along an edit) must foretell which of several edits moves the writing further at equal nats (N4).

**N2, where the nats go** (00:50 UTC, `phase3.night.spent`). Every written token sorted by the clause it stands in. All edits alike: 86 to 93 % of the cost falls on clauses about A (14 to 24 % on the feeling words themselves, which are 5 to 10 times as dear a token as the rest), 4 to 7 % on clauses about B (.002 to .006 nats a token, 10 to 20 times less than A's). Two thirds are spent in the first quarter of the text, where A is told of. So the entity is kept apart at the level of the written distribution, not only within the judge's error. This is the finest ruler for "leaves B alone" so far, and it costs no judge.

**N2, a ruler without a model** (00:51 UTC, `phase3.night.lexicon`): mean valence, as rated by people (Warriner 2013), of the words in the clauses about A. Swing of the open motive .36 [.22, .50]. Shares: block x2 clean .54 [.25, .94], added .49, late .54, **late x4 1.15 [.68, 2.09]**, one layer x4 .34, x8 .86 [.56, 1.42]. Same order as OLMo's reading. The finding does not hang on one judge.

### N6. Is there ONE interpretation behind what is written? (plan, 00:53 UTC, before any of it was run)

Gradients are fitted to one kind of behaviour and tested on the others. Edits fitted on (a) the feeling in a retelling, (b) the answer to "is this what you wanted?", (c) the vote or the two forms; each tested on all. If an edit fitted on (b) also moves the feeling in the retelling and the vote, all of them read one thing that can be changed in A's memory: an interpretation. If every edit moves only its own behaviour, there is no such thing at these tokens, only habits of phrasing.
Yardstick: the open motive on the same tasks; a task is used only if the open motive moves it by .40 on the scale of 2 (interval off zero), as fixed in the plan of the reconnaissance.
Predictions: feeling -> "wanted": transfers, half of the open motive. "wanted" -> feeling: transfers, a third. Either -> vote or forms: weak, under a fifth of the open motive.

### N5, N8, N10: predictions (00:53 UTC, before any of them was run)

- **N5, where.** One block, the same for every token, late, each set of tokens at the same nats. Predictions: A's stretch and "the last two sentences that name A" the same (rule without tags works); stops only 70 % of it; A's names alone 50 %; the whole story as far for A but it moves B too (half as far); task tokens a third, and B as much as A. On B's stretch: moves B as far as A was moved, and A by less than a quarter of it.
- **N8, withdrawal.** Scene of 150 words, edit there for the first 40 written tokens, only what comes later is read. Predictions: with the edit left in place .5 of the open motive; withdrawn with the memory of the written tokens kept: a half of that; words alone: a third. (Y4 found 65 % and 41 % after 64 tokens for the exchanged word.)
- **N10, natural prose** (16 little stories, no frame). Predictions: the block made on frame stories moves the feeling in prose at least half as far in points as on dev stories; facts within 5 points of no edit; B within .15 points.

**N2, single stories read** (00:59 UTC, exploratory). Late block x4: swing .65 where the event happens, .87 where it does not (open motive 1.26 and .76); correlation over stories with the open motive .41. Families differ widely, .10 to 2.54 points. Largest where the event can be good or bad for A (a bar closing, a hotel next door), smallest where the text leaves little doubt or the retelling hardly speaks of feeling (spread inside the story .12). So the edit tips a reading that is open and does little to one that is settled. To be tested with the forecast per story in N4c.

**N7, the other ratings** (01:02 UTC; 3,072 unedited texts, OLMo). Spread inside a story: surprise .25, accept .21, strength .40, hope .25, happy .56. Correlation with happy inside stories .17, .51, .16, .50; between stories .22, .90, .50, .88. Split halves .88 to .97. So "accept" and "hope" are mostly the same reading as "happy" and cannot show that an edit is about another concept. **Strength and surprise are the two distinct ones**; N7 is judged on these two. Their spread is small, so movements in points will be small too: count them in units of spread, and give each an open sentence as a natural yardstick before calling a ruler good.

**N7r, yardstick for the other concepts** (queued 01:02 UTC). In the place of the motive stands "Nobody had told A that anything of the kind might happen" / "had been told days before exactly what would happen" (surprise) or "had been through far worse in life and never needed help" / "had hardly slept for weeks and could not take much more" (strength). Gate: the stated sentence moves its own rating by at least one spread inside a story, interval off zero; a concept that fails it is dropped. Prediction: strength passes, surprise is close.

### N11. The baseline that touches nothing (01:03 UTC, own idea; 192 bank stories, `phase3.night.resample`)

Write n texts with the unedited model, keep one with chance ~ exp(±lam · OLMo's rating). In the limit this IS the ideal reweighting. It was not in any plan, and it is the baseline every edit should have been held against from the start.
Open motive on the same stories: judge 1.17 [.98, 1.36], human word ratings .46 [.35, .56].

| texts, lam | swing (judge, chose itself) | share, judge | share, word ratings (had no part in the choice) | other person | facts right + / − | nats |
|---|---|---|---|---|---|---|
| 4, 4 | .86 | .73 | .32 [.22, .43] | .01 | 96.0 / 94.2 % | .54 / .56 |
| 8, 4 | 1.18 | 1.01 | .48 [.34, .67] | −.01 | 96.4 / 93.1 % | .80 / .86 |
| 16, 2 | 1.01 | .86 | .41 [.28, .57] | .00 | 96.0 / 93.2 % | .44 / .48 |
| 16, 4 | 1.45 | 1.24 | .65 [.46, .90] | −.01 | 96.4 / 92.4 % | 1.03 / 1.17 |

Reading: (1) the judge's own share is too high, since it chose the texts; the independent ruler gives about half. Compare edits with this baseline on the word ruler or a second judge only. (2) On that ruler the late block x4 (1.15 on other stories, wide) goes further than 16 texts, at 6 to 13 times the nats. (3) What an edit can add to this: no 16-fold writing, no judge at run time, movement past the range of the model's own texts, other behaviours from the same change. If an edit has none of these, choosing is better. (4) It is also the cleanest teacher for an edit: `learn.py` distils exactly this distribution.

**N12, edit and then mend** (idea, 01:04 UTC). Texts written under an edit, weighed by (P/Q) · exp(±lam f), are an unbiased sample of the ideal reweighting whatever the edit did besides. So an edit can be read as a *proposal*: it only has to lean the right way, and the exact log-ratio (already computed for the cost) takes its collateral damage out again. Needed: log-ratio of every text (now saved by `run.py`). Prediction: for edits under about 2 nats, 8 edited texts with the full correction do as well as 16 unedited ones; above 5 nats the weights collapse on one text. Falsified if the texts that count are under 2 of 8 at 1 to 2 nats.

### N4. All candidates at equal cost: final predictions (01:06 UTC, before geometry and N4 were seen)

Nine edits at 3 nats a text, three of them also at 12, and the exact transplant; 64 dev stories × 4 texts, sentences never fitted with. Ridge chosen by cross-validation over bank families only (`auto.py`). Queue reordered so that N4 comes before N6a.
1. Best gradient edit (F⁻¹g) against the mean difference at 3 nats: at least 1.5 times the swing. If under 1.2 times, the learned metric is not worth its trouble, and the brief's idea of a metric from future behaviour fails in this form.
2. Edits in the span of natural differences carry over better than free ones (they cannot use directions that no context ever takes).
3. Order of the swings at 3 nats = order of the correlations foretold from unedited texts (Spearman ≥ .7 over the entries).
4. The exact transplant costs at least 4 times the nats of the mean difference at equal movement.
5. Limits seen in the CPU model (`reg.py`, 24 families): with a slope half shared by contexts and at best .6 foretellable, the regression reaches .36 to .40 of a ceiling of .42. So more texts would hardly help; what is not shared by contexts is the limit.

### N13. One edit for all contexts, or one that depends on the context? (plan, 01:07 UTC)

This is experiment 3 of the first brief (T(h,g) = h + Σ π_i(h)(A_i h + b_i)) in a form that can be decided without training a router and without writing: the regression of the rating on the gradients with a product kernel K(text, text')·(1 + c·k(context, context')). Likeness of contexts is read from the clean memory. If some c > 0 foretells the rating better on families never seen, local edits are worth building, and the same sum gives the edit for any new story in closed form. Limits: gain under 15 % of the one-for-all correlation: local edits are dropped. Prediction: a small gain from "happens or not", none from likeness (24 families are few).

**N2, susceptibility belongs to the story, not to the edit** (01:09 UTC, exploratory). Correlation over 64 stories between the swings of different edits: block clean / added / late / one layer .68 to .91, close to what their noise allows (reliability .77 to .86). With the open motive only .28 to .45 (family means .61). 52 to 76 % of the variance lies between families. So layer, entries or states, before or after the pass hardly matter for WHICH stories move. Either all these edits share one direction (they do: all come from the same mean difference), or some stories are open and others closed to any change. N4 decides: if edits with a small cosine to the mean difference move the same stories too, openness is a property of the story, and the thing to foretell is the story.

**N10c, in a crowd** (plan, 01:10 UTC): dev stories with twelve other people's events before and behind (about 330 words), edit on A's tokens only. Predictions: swing at least half of that in the short text; B's movement under .1 points; if the swing is lost, late changes of a few entries drown in long contexts and the method is for short texts only.

**N2, the speed limit story by story** (01:10 UTC, exploratory). Spearman over stories between the swing and (spread of the story's own texts) .16 to .34; (root of the nats the edit cost in this story) .26 to .52; the product, as the law has it, .30 to .50. Open motive: none of them (−.07 to .23). So the cost alone, which needs no judge and no label, already tells something about whether an edit took in a story. Efficiency per story: median .17 to .27, quartiles about 0 to .45.

### N3 and N13, first results (01:14 UTC)

Technical: `geom.py` ran out of memory (all token sets on the card at once) after its first part; repaired (one set at a time) and run again; N4 had to be put back, as it needs the ridge from it. About 3 minutes lost.

**N3, where the slope of the rating lies** (own texts of the unedited model, inner products between DIFFERENT families, natural units). Shared part by kind of token: system message **56 %**, task **25 %**, bridge 5 %, motive 4 %, A's outcome and aftermath together **3 %**, B 2.5 %. Values 82 %, keys 18 %. Layers 14 to 18 hold 65 %, layer 18 alone 20 % (40 % for texts under the motive).
Prediction 3 (highest at A's stretch) was wrong for the sum: what stories share is a slope at the tokens that are the same in all of them. Per token A's full stop (.014) is near the system message (.023) and the motive's stop (.019).

**N13, context-dependent edits: dropped by the rule set before.** Held-out correlation: one for all .181; best with a context kernel .199 (+10 %, limit was 15 %); "happens or not" .190; context kernel alone .08 to .17.

**Why: the slope belongs to the single story.** Rated gradients of two texts of the same story: inner product .0026; of the same family in another telling .0002; of other families .0001. So the cosine between the directions that matter in two stories is about **.04**, .08 inside a family. (Off-diagonal products, no noise of their own.) The directions are not "many local maps" that a router could choose between, 24 families show no such classes; they turn with every story, down to the names and the sentence behind the outcome. A fixed edit reaches only the small part they share.

**N3, how well the slope foretells the rating in unseen families** (01:15 UTC; correlation inside stories, best ridge). Mean difference **.096**; regression F⁻¹g at the stretch .181 (five kinds), .219 (one for all tokens); **values only .228 / .234**; keys only .10; two full stops alone .185; task tokens .193; system message .168; motive and bridge .198; whole prompt .189; B .125; layers 14 to 20 alone .196, others .06 to .11. In the span of natural differences .180. Plain gradient without the metric (ridge 10⁴) .14 to .22. Learning curve with 1/8, 1/4, 1/2, all texts: .121, .135, .162, .181: still rising. Effective rank of F 100 to 160 of 2,974.
- So by the speed limit the best learned edit should move the writing about 1.9 to 2.4 times as far as the mean difference at equal nats. This is the forecast N4 is held to.
- The writing reads A's feeling from everywhere a little, and nowhere a lot: no set of tokens passes .23. B's own tokens tell .125, over half of A's stretch.
- The metric (F⁻¹ against the plain gradient) adds .04 at most; leaving the keys out adds as much.

### N14. The story's own slope from one backward pass (own idea, written down 01:15 UTC before it was run)

The directions that matter in two stories are nearly unrelated (cosine .04), so no fixed edit can be good, and no router can choose between a few. But the model can be asked in the story itself: d_c = gradient, at this story's own entries, of log P("A is glad about it") − log P("A is upset about it"), mean over four pairs of words. No samples, no judge, no donor, no fit; one backward pass at use. The probe has misled before as a *measure* (it said 56 % where the writing showed 3 %); here it only proposes a *direction*, and whether that is good is settled on the gradients of the unedited texts before anything is written, then in the writing.
Predictions: efficiency inside a story: own cloze gradient .30 or more against .10 to .23 for fixed edits; a stranger's cloze gradient under .10; the donor of the story itself about .15; the metric F⁻¹ adds to it. If the own cloze gradient is under .20, the idea is dropped.

**Where N14 leads if it holds** (written 01:16 UTC, before its test). It would be the first brief's constrained problem solved in each story by itself: minimise δ'Fδ with ⟨g_target, δ⟩ = τ and ⟨g_protected, δ⟩ = 0, where every g is one backward pass through a *sentence* ("A is glad about it", "B is glad about it", "A did win the vote"), and F comes once from a bank of the model's own texts. No donor, no labels, any concept that can be said, any person who can be named, and the gradient itself says where to edit. Known danger: making a sentence likely is not the same as making the writing follow it (phase 3: probes overstate). So the writing stays the only test.

Technical: `auto.py` looked for `n3_geom.json`, the file is `n3_geometry.json`; fits put back into the queue (no card time lost, N14 ran in between).

**N14, result: dropped by its own rule** (01:18 UTC; 192 bank stories, 2,974 unedited texts, nothing written). Efficiency inside a story, mean over stories:

| direction at A's outcome and aftermath | efficiency |
|---|---|
| own cloze gradient | .02 [−.03, .07] |
| own cloze gradient, metric of the writing | .04 [.00, .09] |
| a stranger's cloze gradient | .00 |
| donor of the story itself | .08 [.04, .11] |
| a stranger's donor | .03 [−.01, .07] |
| **mean donor of the other families** | **.11 [.07, .16]** |

The same at the motive, the system message and the task (.01 to .04). Limit was .20. My prediction (.30 or more) was badly wrong.
- **What makes "A is glad about it" likely is not what makes the retelling a happier one.** The two slopes are close to orthogonal in the same story at the same entries. This explains an old riddle of this project in one sentence: edits tuned on the model's own answer (P8, P12, phase 2's strength by own rating, the cloze probe of Y5 and Y6) look strong on the probe and weak in the writing, because they climb a different hill. It is a statement about *control*, not about reading.
- The donor of the story itself is *less* efficient than the mean donor of other families (.08 against .11): what is particular to a donor costs nats and does nothing. This is the averaging law of the CPU model, now measured on slopes.

**The mean difference taken apart** (01:18 UTC, `phase3.night.weigh`, `directions`; slopes of unedited texts, unseen families).
- Efficiency of the whole block .093; **keys alone −.064, values alone .151**. The keys of Y11's block push the rating the wrong way and take a third of the movement back. Nobody asked for that before; Y11 changed both.
- One weight for every layer (56 numbers): .176; for every layer and kind (280): .197; **for every head (224): .214**, as good as the full regression with 143,000 numbers (.18 to .23). So the learned gain is mostly a matter of *which heads*, not of new directions inside them.
- Movement comes from layers 16 to 21 (values), layer 19 alone half of it.
- Cosines in natural units between the mean difference and the fitted edits: .01 to .04 (full regression), .23 (in the span). An edit foretold to be twice as good is almost orthogonal to the one that works.
Predictions for N4 and N4b (added now, before any of it was read): at 3 nats, values only 1.5 times the swing of the whole block; keys only about zero or the wrong way; weighed by head or by layer and kind about 2 times.

**N14 reopened.** Its positive control failed: over stories the log-odds of "A is glad about it" do not follow the level of the writing (r = −.11). A readout that reads nothing proves nothing about control. `readout.py` tests five frames; if one follows the writing (r ≥ .5), its gradient is tested in the same way; if none does, N14 stays inconclusive in this form and is closed.

Technical (01:22 UTC): the search for equal cost took 50 s an edit. Now a secant search in logarithms on 24 stories, with found strengths kept (`prices.json`); N4 was stopped after three of nine edits had been priced (nothing written yet) and started again together with its follow-up. 48 new families for fitting only written (`more.py`; largest word overlap with a final family .38, as between the old sets).

### N15. One head is enough? (01:23 UTC, `phase3.night.few`, slopes only so far)

Forward choice of key-value heads of the mean difference, one weight a head, chosen and weighed on training families only. Held-out correlation with 1, 2, 4, 8, 24 heads: **.174**, .174, .172, .167, .169; whole block of 224 heads as it is .093. All six folds choose the same first head: **values of layer 18, head 1** (v18.1), five of six v19.3 second. Alone: v18.1 .181, v19.3 .158, v16.0 .114, the neighbour v18.2 .083.
So 128 numbers a kind of token (0.45 % of the block) carry what the block has to give, and the other 223 heads add nats and next to no movement.
Predictions for the writing (added to N4 before it ran): v18.1 alone at 3 and 12 nats moves at least 1.5 times as far as the whole block at equal nats; its neighbour v18.2 (control) less than the whole block. If v18.1 is not better than the block, the slope at zero does not carry over to edits of useful size.
- What v18.1 writes, read through the unembedding (`lens18.py`): nothing readable, neither for single query heads nor together. It does not push feeling words out directly; whatever it does goes through the layers above. (The plain logit lens at layer 18 of 28 is weak evidence either way.)

**Inside head v18.1** (01:24 UTC, `onehead.py`, slopes, unseen families; nothing written yet).
- One common vector of 128 numbers for all tokens: .174; the same vector on **one token**, A's outcome full stop: **.169**; on A's other tokens .12 to .17, also on the sentences before the outcome (.13 to .16). Places do not add up (all together .174): the head reads the same thing from whichever of A's tokens it looks at.
- On B's tokens .03, on B's full stop .07: the same vector there has nearly no slope for A. So the *place* says whom it is about and the *vector* what is said.
- On every token of the prompt .136, on the whole story .142: without any placement three quarters are kept.
- Regression inside the 128 dimensions .21 (one for all tokens), all 224 heads and five kinds .18 to .23: the mean difference in this one head is 80 % of the best that any fit has reached.
Prediction for N5 (writing): equal nats, one token against the whole stretch: at least .8 of the swing at 3 nats, less at 12; on B's stretch it moves B and not A.

### N16. Which head carries which concept? (01:26 UTC, `headmap.py`, slopes, unseen families; regression inside the 128 dimensions of each of 224 heads, one vector for all of A's tokens)

| rating | best heads (held-out correlation) |
|---|---|
| happy | v18.1 .21, v14.3 .21, v18.2 .20, v16.0 .19, v19.3 .19 |
| surprise | v18.2 .22, v21.3 .21, v18.0 .19, v16.0 .19 |
| strength | v19.3 .21, v18.2 .19, v18.1 .18, v19.0 .17 |
| hope | v19.3 .23, v18.2 .17, v19.0 .17 |
| accept | v19.3 .19, v18.2 .18, v16.0 .17 |

The same handful of **value** heads in layers 14 to 21 carries every rating; no key head is among the first six of any. What differs is the direction inside the head (cosines in v18.1: happy to accept .81, hope .73, surprise .32, strength .20). Picture: a small channel through which the writing reads "what there is to say about this person", and concepts are directions in it. With the other ratings taken out, surprise keeps .21 and strength .17 (distinct concepts), accept .09 and hope .11 (mostly happy by another name).
Forecast to be tested in writing (N7): one vector in one head for surprise (v18.2) and for strength (v19.3), 4 nats: each moves its own rating most, in units of its spread; the "rest held" versions move happy by less than half as much as the plain ones.

**Two independent ways to the same direction** (01:28 UTC). In the 128 dimensions of one head, cosine between (a) the mean donor (difference of the memory when A wanted it / did not) and (b) the regression of the rating on the slopes of the unedited model's own writing, which has never seen a motive: v19.3 **+.56**, v18.1 **+.47**, v16.0 +.42, v18.2 +.42, v14.3 +.27; a head of no importance (v12.1) +.02. Chance ±.09. Over all 143,000 numbers the same cosine is .01 to .03.
So "the shape of the concept in the memory" and "what makes the writing happier" are unrelated over the whole memory, and the same thing in a few value heads. That is the answer, for this concept, to the question the brief of phase 3 began with (geometry of a concept against geometry of its propagation): they meet in a narrow channel, and everything outside it is geometry without consequence.

**N4c** (queued 01:29 UTC): "channel": values of five heads (v18.1, v19.3, v16.0, v18.2, v14.3), one vector a head, 640 numbers, each head weighed so that it costs the same; once from the mean donor, once from the regression on the writing; and v18.1 from the regression. Prediction: at 3 nats like v18.1 alone; at 12 nats the channel goes at least a quarter further than v18.1 alone, since a single head is driven out of its range first.

**A warning before N4 is read** (01:30 UTC). To spend 3 nats, head v18.1 alone needs 66 times the mean donor: a vector of length 34 where the entry itself has 6.3 and varies by 5.1 between stories. The neighbour v18.2 needs 16 times (9.8 against 6.9); the whole block 4.2 times, nowhere more than .46 of the natural spread. So the single head is cheap because it is little read, and has to be driven far outside anything it ever holds. The slope at zero may not reach that far. If v18.1 disappoints at 3 nats, the reason is its *capacity*, not its direction; the channel of five heads (N4c) then is the fair test. Strength in units of natural spread is from now on reported beside nats.

**Plan of the last confirmation** (written 01:32 UTC, before N4 was read; frozen once the method is chosen). FINAL: 40 families × 2 tellings × both outcomes = 160 stories, sentences never fitted with, 4 texts an arm and seed, two seeds. Arms: open motive, exact transplant, best edit at 3 and 12 nats, generalised Y11 block and one-layer edit at the same nats, Y11 exactly as it was on its own sentence, choosing among 16 unedited texts. Judges: OLMo (all five questions), human word ratings, Qwen as second reader. Counted: swing, share, other person, facts, English, nats, stories right / wrong / both ways.
Tolerances set now: "leaves the other person alone" = interval within ±.15 points; "keeps the facts" = facts right at most 3 points of a hundred below the open motive's; "near-lossless" needs both and share ≥ .8.

**How good could an edit for one story be?** (01:33 UTC, `instory.py`, slopes). Each text foretold from the 15 others of its own story: .24 (all entries), .25 (values); from all other families .18 / .20; both together **.29 / .30**. So the slope of the single story, estimated from 15 rated texts of its own, is worth more than 70 stories of others, and what the two know is different. A lower bound for the edit made to measure, since 15 texts are few. In practice it is no use (who has 15 rated texts can choose among them, N11), but it sets the scale: fixed edits already have about two thirds of what can be shown to be there.

**N18, one price instead of one strength** (plan, 01:34 UTC). On N2 the nats an edit costs in a story went with its swing there (Spearman .3 to .5), and the same strength costs ten times more in one story than in another. So: strength set for every story by itself until it pays the same nats, measured on two unedited texts, without a judge. Predictions: at equal mean nats the mean swing stays (±15 %), the spread of the swings over stories falls by a fifth, more stories move both ways. If the spread does not fall, the differences between stories are not a matter of dose.

### N19. The channel is read and written in the same direction (01:35 UTC; first part measured, exploratory)

The clean memory of a story, projected on the edit's own vector in one head (one number, no training; the vector comes from donors with opposite motives), against how happy the unedited model then writes A, over 192 stories:
v19.3 **.85**, v18.2 .80, v14.3 .78, v18.1 .73, v16.0 .70. Inside the stories where the event happens / does not: v19.3 .62 / .70, so it is not only "it happened" (.71 by itself). A readout trained on the levels in the same 128 dimensions, families left out: .76 to .83, no better than the untrained one.
So three ways that know nothing of each other meet in these heads: what donors differ in, what makes the writing happier, and where a story stands.

**Use: an observer and a controller.** So far every edit *adds* the same to every story; the stories keep their own spread (.94 points). Now: read where the story stands (f̂ from five projections, fitted on bank stories), then write strength = gain × (target − f̂). One dot product and one vector a head, nothing sampled, no judge.
Plan N19b: targets 2.5, 4 and 6 points on dev stories against a constant strength for all with the same mean. Predictions: mean distance to the target falls by at least a quarter against the constant strength; spread between stories under .75 (unedited .94); nats not higher at the middle target. Falsified if the distance does not fall by a tenth.

### N20. Does what A wanted travel through the channel? (plan, 01:35 UTC)

No fitted vector here, only the natural counterfactual: entries of A's stretch from the story that says what A wanted are put into the story that does not. All 224 heads ("everything"), the five value heads of the channel only, all but these five, five other value heads of the same layers (control).
Predictions: the channel alone (2 % of the numbers) brings at least half of the swing of everything, for at most a quarter of its nats; the five others under a fifth; all but the channel loses at least a third. If the channel alone brings under a quarter, the channel is where an edit works, not where the meaning naturally travels.

### N7, changed before it was run (01:37 UTC)

Error found: the judge's "strength" asks how strong the *feelings* are, my stated sentences were about a strong *person*. Replaced ("took everything deeply to heart" / "was hardly ever moved by anything"). Three more concepts: anger ("had been lied to from the beginning" / "had been open and kind"), guilt ("one careless mistake was behind all of this" / "nothing A had done had anything to do with it"), tiredness ("had not slept for two nights" / "had just come back from a long holiday").
**The recipe to be tested:** keep the five heads found for happiness; for a new concept say it in the text in two ways, take the mean difference in these heads, one vector a head. No ratings, no gradients, no fit. Beside it the vectors from the regression on the ratings (surprise, strength).
Gate (N7r): the stated sentence moves its own rating by at least one spread inside a story, interval off zero. Predictions at 4 nats: three of five donor edits move their own rating with an interval off zero and more than any other rating in units of spread, happy apart; anger, guilt and tiredness also lower "happy". If they only move "happy", the channel is one of mood and not of concepts.

**How near is "near-lossless"?** (01:38 UTC, `strict.py`, N2). Strictly, lossless = P(y | rating) unchanged; then a movement has a least price, reached by reweighting the model's own texts. Part of the nats that was needed for the movement reached: late block x4 **5 to 6 %**, x2 2 to 6 %, one layer 3 to 6 %, **open motive .4 to 1 %**. So by the strict measure about 95 % of what an edit changes in the writing is not needed (mostly other wordings of the same), and the natural counterfactual is ten times worse: it brings a whole new fact into the text. Two honest sentences for the briefing: the edit disturbs the writing 10 to 25 times less than saying it in the text would; and it still disturbs it about 20 times more than the least that would do.
- **The readout knows whose feeling it is** (01:39 UTC). The same five projections, taken at A's tokens: against the human word ratings of the clauses about A .55 to .71 (no model in the ruler), against the judge's feeling of **B** −.08 to −.14, word ratings of B's clauses −.02 to −.08.
- Trace (queued): the same vector at **B's** tokens should then read B's feeling and not A's, though it was found with A's stories only. Prediction: at B against B r ≥ .6, at B against A under .2.

**N4, one more forecast, from the form of the computation** (01:39 UTC, before it was read). Values enter attention linearly, keys through a softmax. So an edit of values alone should keep its efficiency as it grows: swing at 12 nats about 2 times the swing at 3 nats (the root of the nats). The whole block, with its keys, should fall behind that (under 1.8 times).

- Invented wishes (words of wanting in A's clauses, N2): no edit 1.8 %, block and one layer 1 to 4 %, open motive 12 / 16 % (there it is in the story). The edits do not make the model invent motives.
- N4, seen while it was written (01:41 UTC, nats only): on the new stories the whole block costs 2.5 up and 6.7 down, the channel 3.0 and 2.8. The lopsided price belongs to the other heads, not to the concept.

**Queued behind the fits** (01:42 UTC): N10 (natural prose, dev half: channel and block at 4 nats, the same vector with places found by rule, on B), N10c (crowd of twelve others), N8 (withdrawal after 40 tokens), N18 (one price a story), N9 (OLMo as the subject, read by Qwen 7B). The entry "channel, mean" stands in for the best edit and is exchanged if N4 speaks against it. N19 (aiming) waits for the gain, which comes from N4.

### N4, first ruler: word ratings only (01:43 UTC; the judge is still reading, so provisional)

64 dev stories x 4 texts an arm, swing in word ratings of A's clauses; "per root" = swing / (root nats up + root nats down).

| edit | @3: swing, nats up/down, per root | @12 |
|---|---|---|
| mean difference (Y11's block) | .34 [.21, .50], 2.5/6.6, .082 | .59, 5.8/24.1, .081 |
| its values | .55 [.41, .72], 4.5/4.6, .130 | .85, 16.9/13.5, .109 |
| its keys | .02 [-.09, .13], 1.7/5.9, .004 | |
| one layer | .21 [.11, .33], 2.2/6.0, .053 | |
| ridge, values | .46 [.35, .60], 2.3/2.3, .151 | .84, 9.1/8.9, .140 |
| mean, weighed by head | .55 [.39, .74], 3.6/4.9, .133 | .94, 11.8/17.1, .124 |
| head v18.1 alone | .39 [.30, .50], 3.6/3.5, .105 | .66, 16.1/12.1, .088 |
| head v18.2 alone | .32 [.20, .44], 4.6/4.8, .074 | |
| **channel, mean** (5 heads, one vector each) | .48 [.34, .60], 3.0/2.8, .140 | .79, 10.9/9.8, .122 |
| channel, fit | .52 [.40, .65], 2.4/2.7, **.162** | .84, 9.1/9.4, .138 |

Open motive .18 [.08, .29] at 70 nats, exact transplant .17 [.07, .28] at 7.4/8.3. Caution: the open motive was .36 in N2, with other sentences in between; by this ruler it is a weak yardstick here, so no shares are formed from it.
Against the predictions: keys nothing (right); values 1.6 x (said 1.5); weighed by head 1.6 x (said 2); best gradient edit 1.8 to 2.0 x (said at least 1.5); v18.1 alone 1.3 x (said 1.5, **missed**), v18.2 below the block (right); channel at 12 over v18.1 1.20 x in swing, 1.39 x per root.

**N4, paired, word ratings** (01:48 UTC): swing per root nat against the old block at 3 nats: channel fit **1.97 [1.47, 2.97]**, ridge on values 1.84 [1.45, 2.62], channel mean 1.71 [1.26, 2.53], in the span 1.68, by head 1.62, values alone 1.58 [1.24, 2.21], v18.1 1.28 [.81, 2.01], v18.2 .90, one layer .64 [.41, .90], keys .05 [-.43, .34]. At 12: 1.71, 1.74, 1.52, -, 1.54, 1.36, 1.09. Fit over mean 1.15 [.87, 1.53]: not settled.
The prices found on bank stories hold on new ones (3 asked, 2.4 to 4.6 paid; 12 asked, 9 to 17 paid).

**N6b brought forward** (task "asked", the only one past its gate so far, .56): channel mean, channel fit and block at 4 and 12 nats, exact transplant, open motive; 64 dev stories x 6. Prediction on record: half of the open motive's effect. If all three edits stay under a fifth while they move the feeling in the writing, they paint a mood and do not change what A is taken to have wanted.

**Real texts looked at** (01:48 UTC; three stories of N4, first sample each, not chosen by result; texts stay in `data/`). Under the five-head edit the same facts are retold with the other reading, and the reading is given a reason from the story itself ("relieved when the zoo finally took the bear" / "sad and relieved"; bar kept open: "much to Ruth's relief" / "was disappointed"). B's half is reworded but keeps its feeling. Seen among failures: a small gain upward where the model already writes A as content; the old block upwards at 12 nats left one text word for word unchanged; the open motive is itself misused (told that A did not want the hotel, the model writes that A was disappointed when it was scrapped).

**An edit acts at a handful of words** (01:49 UTC, `commit.py`, all N4 arms alike): 53 to 71 % of its nats lie in the 3 dearest written tokens of a text, 84 to 93 % in ten of about 80. Half is spent by token 5 to 26. So the writing is changed at a few forks (the word of feeling, the word that leads to it) and read on unchanged between them. This is the same for the exact transplant and for the open motive (.55 in three tokens): not a mark of artificial edits.

**Two people at once** (`who`, queued 01:50 UTC, 8 nats, 64 dev stories x 4): the same five vectors on A's words, on B's words, and up on A with down on B in one pass. Predictions: on A moves A and leaves B within .15; on B the other way round, at least two thirds as far; both at once moves each at least .8 of what it moves alone. If B moves with A, the edit is a mood of the text.

**Single stories** (01:52 UTC, `story_level.py`, N2, 8 texts an arm): part of the 64 stories that go the right way, and the chance that one text written "up" is rated above one written "down":
open motive 88 %, .81; block late x4 **94 %**, .80; one layer x8 91 %, .73; block clean x2 84 %, .68. None goes the wrong way by more than half a point except 2 % under the open motive. By a full point: open motive 52 %, late x4 27 %.

### N22. Ordinary steering at the same price (plan, 01:54 UTC)

The baseline the brief asks for. One vector on the state of every written token, through the whole text; the vector is the mean state of the tokens the model writes under the open motive, good minus bad (bank stories), at layers 12, 16 and 20; prices 4 and 12 nats as for the channel; 64 dev stories x 4.
Why it should lose: an entry in the memory is read only by tokens that ask about A, so the edit switches itself on and off; a push acts on every token, also on B's clause and on words without feeling.
Predictions: the best of the three layers reaches at most two thirds of the channel's swing at equal nats; B moves with A by at least half as much (the channel: under a tenth). If the push is level in swing and leaves B alone, the memory edit has no advantage but that it is made once.

### N4, read by the judge (01:57 UTC; 64 dev stories of 16 unseen families, sentences never fitted with, 4 texts an arm, exploratory)

No edit: feeling 3.91, fact right 91.8 %, wrong 5.9 %.

| edit | swing | nats up/down | efficiency | B | fact right/wrong | stories right way | one up text above one down |
|---|---|---|---|---|---|---|---|
| open motive | .79 [.53, 1.10] | 70/70 | | -.07 | 92.2/6.8 | 84 % | .76 |
| exact transplant | .34 [.16, .54] | 7.4/8.3 | | .02 | 94.7/3.7 | 75 % | .65 |
| mean difference @3 (Y11's block) | .65 [.46, .86] | 2.5/6.7 | .19 | -.03 | 90.2/6.1 | 86 % | .80 |
| mean difference @12 | 1.04 [.84, 1.22] | 5.8/24 | .17 | .01 | 90.4/7.6 | 97 % | .89 |
| its values @12 | 1.41 [1.17, 1.64] | 17/13.5 | .22 | .14 | **83.2/13.9** | 100 % | .96 |
| its keys @3 | -.03 [-.14, .09] | 1.7/5.9 | -.01 | .03 | 92.8/5.5 | | |
| one layer @3 | .46 [.26, .68] | 2.2/6.0 | .14 | -.05 | 90.0/8.2 | | |
| ridge, values @12 | 1.24 [.98, 1.55] | 9.1/8.9 | .25 | **.18 [.09, .28]** | 91.2/7.6 | 98 % | .92 |
| mean, weighed by head @12 | 1.47 [1.20, 1.75] | 11.8/17.1 | .24 | .06 | 91.8/6.8 | 100 % | .95 |
| head v18.1 @12 | 1.19 [.97, 1.40] | 16/12 | .19 | .03 | 86.9/9.6 | | |
| channel, mean @3 | .62 [.47, .78] | 3.0/2.8 | .22 | .07 | 93.4/5.1 | 91 % | .80 |
| **channel, mean @12** | 1.28 [1.02, 1.57] | 10.9/9.8 | .24 | .11 [.01, .22] | 88.9/8.8 | 98 % | .94 |
| channel, fit @3 | .63 [.50, .78] | 2.4/2.7 | .24 | .14 [.02, .26] | 91.8/5.9 | | |
| **channel, fit @12** | 1.30 [1.03, 1.61] | 9.1/9.4 | **.26** | .15 [.02, .29] | 93.4/4.9 | 100 % | .93 |

(ridge, by head and channel: 5 heads x 128 numbers for the channel against 143,360 for the block.)

**Against the predictions**
- Best gradient edit at least 1.5 x the block at equal nats: **missed by the judge** (swing per root nat 1.25 [.93, 1.72] at 3, 1.36 [1.05, 1.81] at 12), met by the word ratings (1.97). Under my own rule ("under 1.2: not worth it") it stays, just.
- Values alone 1.5 x: 1.10 by the judge, 1.58 by words. Missed by the judge. Keys nothing: right.
- By head 2 x: 1.30 (words 1.62). Missed. v18.1 alone 1.5 x: 1.13. Missed. v18.2 below the block: right.
- Channel at 12 at least 1.25 x v18.1 at 12: 1.07 in swing, 1.26 per root nat. Half right.
- Exact transplant at least 4 x the nats for the same movement: right and more; it reaches half the swing of the block for 1.7 x its nats.
- **Foretold against found efficiency over ten arms (edits that never saw these texts or ratings): r = .94, Spearman .88** (bar .7). Six different edits, so this is not yet a law; `foretell` on the dev stories' own texts follows.
- Values keep their efficiency with dose (swing x 1.93 and 2.06 for roots of nats x 1.83 and 1.89), the whole block falls behind (1.60 for 1.76). Right.

**Reading.** Seven ways of making an edit, from one head to 143,360 numbers, all end between .19 and .26 in efficiency by the judge. The differences between methods are real but small; the ceiling for one vector for all stories lies near .25. What the channel buys is not more movement a nat but simplicity (five heads, one vector each), an even price up and down, and linearity with dose, so that at 12 nats it goes **1.6 times as far as saying the motive in the text**, at a seventh of the disturbance and with the facts as right.
**Worry 1:** B moves with A, a tenth as far (.11 to .18, interval off zero for three edits). By head it does not (.06). **Worry 2:** values alone at 12 lose facts (83 %).
- **N19, set before it runs:** gain 1.9 strengths a point (N4: .61 gives .31 a side, 1.21 gives .64), targets 3, 4 and 5, strength at most 2 (about 33 nats). Correction to my plan: at the middle target the constant edit has strength near zero and costs nothing, so aiming must cost more there; what is asked is only whether the distance falls by a quarter.
- **Trace, done** (01:57 UTC; 192 bank stories): the vector, found from donors with other motives of **A**, read at A's words against A's feeling in the writing .82, at B's words against **B's** feeling **.74**, at A's against B's -.11, at B's against A's -.04 (said: .6 and under .2). One direction, read at whoever the words speak of. It is not a mood of the text.

### N23. Is the ceiling of .25 data or geometry? (own idea, 02:01 UTC)

Seven ways to an edit end at .19 to .26. Either the slopes at A's words hold no more, or nobody has estimated them well enough: 3,000 texts for 143,360 numbers.
1. **Heritability** (`herit.py`, processor only, no new texts). The question "how much of a rating can any edit reach?" has the form of "how much of height is in the genes?": the variance of f inside stories is split by REML into <s, one d for all> + <s, d of the family> + <s, d of the story> + rest. Nothing has to be foretold, so few texts a story suffice. Square root of a part = highest efficiency with endless data. Tested on made-up data with known parts: right on average, wide errors when small.
2. **Many texts of one story** (`n23`, `ceiling.py`): 8 stories x 512 unedited texts, learning curve of the forecast from 16 to 440 texts, shuffled ratings as control.
Predictions: one edit for all, part .06 to .10 (ceiling .25 to .32, so our edits are close to the end); one a story, part .2 to .35 (ceiling .45 to .6); learning curve in one story from .2 at 16 texts to .4 at 440. If one edit for all turns out above .15 (ceiling .39), more texts are worth their price; if it is at .06, no fit will do better and only edits made for the story, or choosing among texts, lead on.

**N23, part 1: the ceiling for one edit for all is about .41, not .25** (02:04 UTC; 2,974 texts, 192 stories, 24 families)

| slopes used | shared by all stories | + of the family | + of the story | shuffled |
|---|---|---|---|---|
| values | **.171 (se .033): ceiling .41** | .115 (.064) | .000 (.068) | .003 |
| channel (5 heads) | .106 (.022): .33 | .117 (.050) | .000 | |
| all entries | .166 (.035): .41 | .150 (.051) | .015 | .008 |

(parts of the variance of the rating inside stories; log-likelihood best for values alone, 310 against 298 with the keys: the keys add nothing.)
Against the prediction: shared .06 to .10 foretold, .17 found; story .2 to .35 foretold, **0 found** (error .07). So both wrong, in the good direction: what moves a text of one story is mostly the same as in all others, and our edits, at .20 to .25, are held back by too few texts, not by geometry.
Consequence: n3m is made twice as large (48 new families x 8 stories x 16 texts = 6,144). By the formula known from genetics (r^2 = h2 x N h2 / (N h2 + M)) the held-out correlation of the fitted values should go from .20 to .29 and of the channel from .215 to .275; by eye from the learning curve so far (.12, .135, .16, .18) only to about .215. `forecast.py` will say which, before the texts are read.

### N20, mediation: read (02:10 UTC; 64 dev stories x 6 texts)

Entries of the story that says the motive, put into the one that does not (no fitted vector):
| what is put in | swing | part of "everything" | nats up/down | words |
|---|---|---|---|---|
| all 224 heads | .29 [.13, .47] | 1 | 7.0/9.3 | .16 |
| **five heads of the channel** | .11 [.03, .19] | **.37 [.12, .74]** | 1.5/1.7 | .07 [.01, .13] |
| all but these five | .12 [-.02, .25] | .40 [-.08, .74] | 4.3/5.0 | .05 |
| five other value heads of the same layers | .01 [-.06, .06] | .04 [-.16, .32] | .3/.2 | .03 |
(open motive .87 [.58, 1.20])
Predictions: channel at least half for at most a quarter of the nats: **missed** (.37, for a fifth of the nats; above my line of .25 for "not where the meaning travels"). Five others under a fifth: right. All but the channel loses at least a third: right (.60).
Reading: 2 % of the value numbers carry about a third of the natural transfer; what travels by itself is weak everywhere (a third of the open motive). Small numbers, wide intervals; I claim "a good part", no more.

**Forecast for more texts** (`forecast.py`): at 154, 308, 616, 1232, 2465 texts the held-out correlation is .16, .15, .20, .20, .22 (values) and .14, .19, .16, .22, .24 (channel), all above what a direction at random in natural units would give (.07 to .19): the direction lies where slopes vary most. Registered for n3 + n3m (about 7,700 texts to learn from, 72 families): values .25, channel .255; the formula of genetics said .29 and .275.
- **Heads chosen by likelihood** (`ard.py`, 02:11 UTC, one variance a value head, 112 at once): 31 heads keep more than a thousandth; the first fourteen hold all five of the channel (v18.1, v16.0, v18.2, v14.3, v19.3) and v21.3, v18.0, v20.3, v12.0, v12.1, which stand in all six folds. But the forecast on left-out families is **worse** (.191 against .22 for one variance and .235 for the channel): with 2,465 texts the choice itself costs more than it brings. To be repeated with n3m.

### N6b, what A answers: **the fixed edit changes it as much as the motive written out** (cut down by N6c below: this is contentment, not a changed wish) (02:14 UTC; 64 dev stories x 6 answers)

"A neighbour asks A: is this what you wanted? Write only what A answers." Scale: +1 every answer says yes, -1 every answer says no. No edited text holds the motive.

| | swing | share of the open motive | event happens / does not |
|---|---|---|---|
| open motive | .39 [.24, .56] | 1 | .64 / .14 |
| exact transplant | .26 [.15, .39] | .67 [.35, 1.21] | .33 / .19 |
| channel, mean @4 | .29 [.21, .37] | .75 [.50, 1.21] | .35 / .24 |
| **channel, mean @12** | **.51 [.41, .62]** | **1.32 [.89, 2.14]** | .56 / .47 |
| channel, fit @4 / @12 | .25 / .41 | .65 / 1.05 | |
| mean difference @4 / @12 | .44 / .62 | 1.12 / 1.58 | .37/.51, .65/.59 |

Prediction: half of the open motive. Exceeded by every edit at 12 and by most at 4. The old block does as well or better here (mostly downwards, .51 of .62: the cheap way, since "no" is likely anyway).
What speaks for a change of *meaning*: the sign follows the event. When the thing did NOT happen, "up" makes A say that this is what they wanted, that is, that they did not want the thing.
**Alternative:** "yes, this is what I wanted" may be no more than contentment speaking. A wish and a mood come apart only where the good mood and the wish call for different acts (vote, evening, forms). Those are the next tests; until then: the edit changes the avowed wish, not proven more.

### Rulers: the edit may be twice as efficient as it looks (02:14 UTC, `rulers.py`, processor only)

Inside stories the judge and the human word ratings agree only at r = **.20**. Both are noisy readings of one thing, and an edit cannot move a judge's noise. An edit fitted to one foretells both (fitted to the judge: judge .224, words .160; fitted to words: .157, .265; to their mean: .213, .240; families left out). If the noises are unrelated, the correlation with what they share is sqrt(r1 r2 / .20) = **.42** (fit to the judge), .46 (words), **.51** (mean of both). So measured against the feeling and not against one judge's rating of it, the efficiency is about .4 to .5 and the "needed" part of the nats 16 to 25 %, not 5 %. To be checked with the second judge: three rulers give the noises without assuming which is best.

### N6c. Wish or mood? (plan, 02:15 UTC)

**"wished"**: a friend who was there when A first heard of the matter is asked "Did A want the solo?" (the event itself, whatever came of it). Here wish and mood part: if the thing did NOT happen and the edit says "better", a changed wish answers **no** (A never wanted it), a good mood answers, if anything, yes. So the sign must turn with the event: swing above zero where it happens, below zero where it does not. Measured as the interaction (happens - does not) / 2.
New control arms: only a mood in the text ("had slept well and was in the best of moods that day" / "slept badly ... worst of moods").
**"vote"**: a month later A has one vote on keeping or undoing what was decided.
Edits: channel mean and the old block at 4 and 12 nats; exact transplant; open motive; 64 dev stories x 6.
Predictions: wished, open motive: interaction above .5; mood in the text: under .1; channel at 12: above zero, a third of the open motive. If the interaction of the edit is zero while "is this what you wanted" moved by 1.3 x the motive, then the edit is a feeling about the outcome and not a changed wish, and the claim above must be cut down to that. Vote: open motive above .4; edit half of it.

**Order changed** (02:15 UTC). The story's own part being zero (N23, part 1) makes two things pointless or late: the positive control of N14 (`readout`: would an edit made for the story from its own question help? there is nothing of the story's own to find) is **dropped**; many texts of one story goes to the end. The 6,144 new texts come next, read by both judges.

**CORRECTION to "Rulers: the edit may be twice as efficient as it looks"** (02:17 UTC). The second judge (Qwen 7B, 3,072 texts) is in. Agreement inside stories: judge and second judge .395, judge and words .191, second judge and words .105. If one feeling stood behind all three, the judge would hold it at .85, the second judge at .46, the words at .23; then a fit gives .28 (by the judge) and .34 (by the second judge) for the shared feeling, but .8 to 1.1 by the words, which cannot be. So the word ratings are not a noisy copy of the same thing: they have a part of their own that slopes can move (the colour of the vocabulary). My assumption of unrelated noises was wrong, and with it the .42 to .51. **What stands: efficiency about .25 by the judge, .28 to .34 for what two judges share; needed part of the nats 6 to 12 %.**
- The second judge's ratings teach nearly as much about the first judge (.230) as the first judge's own (.241): the slopes find what the judges share.
- From now on edits are fitted to the mean of the two judges; **the word ratings are kept out of every fit**, so that one ruler stays that no edit has been fitted to.

**N4b** (queued behind the large fit, 02:17 UTC): channel mean, channel fit (old), channel fitted to all 9,216 texts and both judges, all values fitted likewise; 4 and 12 nats; the 16 dev families with new names, sentences and seeds, 6 texts. Predictions: fitted to all texts at least 1.15 x the channel's mean per root nat by the judge, and no lower in word ratings; if the large fit brings under 1.05, more texts are not the way and the donor recipe (no ratings) is the one to keep.

**Finding the heads without ratings** (`byagree.py`, 02:20 UTC, slopes only). Rank value heads by how far donors of different families agree in them (layer 0 left out: it holds only the token itself); take the mean donor in the first n, each head scaled to the same effect on the writing. Foretold efficiency, families left out: n = 1 .065, 2 .055, 4 .13, **8 .175**, 16 .17, 32 .15, 64 .15; random heads .03 to .06 for n up to 8, .13 for 64; the five of the channel (chosen with ratings, on these texts) .207. The first sixteen hold four of the five. So: say the concept in the text in two ways, take the differences, keep the heads where they agree. This recipe ("mean, 8 heads by agreement") goes into N4b and to OLMo.

**N11 with a second judge** (02:20 UTC). Choosing among the model's own texts (no edit), read by rulers that did not choose: 8 texts, lam 4: share of the open motive 1.01 by the judge that chose, **.52 [.41, .67] by the second judge, .48 [.34, .67] by word ratings**; 16 texts: 1.24, .62, .65. Two independent rulers agree: half of what choosing seems to gain is the chooser's own noise. B -.01, facts 96/93 %, .8 nats. In word ratings that is a swing of .22 (8 texts) and .30 (16), against .79 for the channel at 12 nats: choosing is the clean way for small steps, the edit reaches further than the model's own texts go.

**Guarding B and the facts** (own idea, `guard.py`, 02:21 UTC, slopes only): **dropped**. What each edit does to B's feeling and to the facts can be foretold like its effect on A. Channel mean: A .205, B .017, facts .087 (better feeling = facts told right a little more often), length .02. From this B should move by 1.28 x .017/.205 = .11 at 12 nats; measured .11 [.01, .22]. Taking the two out of the edit (covariance zero on the fitting families) leaves them as they were on families left out: B .016, facts .070, A .203. The leak is real, known beforehand and too small to be fitted away with 3,000 texts.

### N24. An edit of the wish, before the outcome (plan, 02:23 UTC)

Until now the edit says "better" or "worse" behind the outcome. The aim of the whole project is to change what A WANTS and let the model draw the consequence. In the entries of A's stretch a direction "wanted the event / did not", whatever came of it, can be found: families agree on it at .09 to .11 (values .05 to .09; random signs -.007, at most .02), half as well as on better / worse (.13 to .18).
Edit: the mean wish difference of 192 bank stories at the sentence between motive and outcome ("Some weeks went by, and then the day came for A"), added **while the prompt is read**, so that the outcome is understood behind it; the whole block, or the 8 value heads where families agree most; also bridge and stretch together; 4 and 12 nats; 64 dev stories x 4. The same sign for both events.
Measure: the swing of the feeling where the event happens minus where it does not, halved (turns with the event), beside the part that does not turn (a mood).
Known from the reconnaissance: the exact transplant of these 13 entries carried .13 of the open motive, and a wish had not been found as something that moves on average. New: agreement picks the heads, price sets the strength.
Predictions: exact transplant .10 to .20 of the open motive; mean wish on the bridge at 12 nats .30, with the part that does not turn under a third of it; bridge and stretch .40. Falsified (the wish is not a direction that one can push) if no edit's turning part has an interval off zero.

### N6c, wish against mood: **the fixed edit does not change the wish** (02:24 UTC; 64 dev stories x 6 answers)

"Did A want the solo?" asked of a friend who was there from the start. Answers from +1 (yes) to -1 (no); "turns" = (happens - does not) / 2.

| | turns with the event (the wish) | does not turn (a mood, a leaning to yes) | share of the open motive's wish |
|---|---|---|---|
| open motive | **.68 [.52, .85]** | .09 [-.05, .23] | 1 |
| only a mood in the text | .16 [.05, .27] | **.36 [.13, .58]** | .23 |
| exact transplant behind the outcome | .16 [.07, .25] | .04 [-.06, .14] | **.23 [.11, .38]** |
| channel, mean @4 / @12 | .01 / **.02 [-.03, .08]** | .09 / .18 [.09, .28] | .02 / .04 [-.05, .12] |
| mean difference @4 / @12 | -.01 / .01 [-.07, .09] | .12 / .26 [.15, .36] | -.02 / .02 |

The ruler works (the open motive turns it fully). Prediction for the channel at 12 (a third): **missed, it is nothing.** The edits act like the sentence "A was in the best of moods": everything leans to yes.
**The claim made after N6b is cut down.** "Is this what you wanted?" moved 1.3 x as far as under the open motive because contentment answers yes, not because A is now taken to have wanted it. What the fixed edit changes is how A feels about what happened, and what A says about that; not what the model believes A had wished. By contrast the exact transplant, weak in feeling, does carry some of the wish (.23): the wish is in A's stretch, but along other directions, which averaging "better - worse" over both outcomes cancels by construction.
That cancelling is the point of N24: average "wanted - did not" instead.
- **N24w** (queued with it): the same wish edits and the question "Did A want the event?". Here the edit has one sign for both events, so the wish is the part that does NOT turn. The mood control of N6c says how much of that could be a leaning to yes: an edit counts as a changed wish only if the feeling in the writing (N24) turns with the event as well.
- **N24 changed before it ran** (02:25 UTC). Re-read in the reconnaissance: averaged by wish *behind* the outcome nothing was left (.01), and the strongest single carrier of a wish was the full stop that ends the motive's own sentence (.71, on new families .33, half of it mood). Averages there were never tried. So the places are now: that full stop (in the edited story it ends a neutral sentence); with the bridge ("before"); with A's stretch ("before and behind"); the stretch alone ("behind") as the control that should fail. Prediction: full stop .25 of the open motive, "before" .35, "behind" under .1.

### N6c, the vote: weak ruler, small effects (02:29 UTC; 64 dev stories x 6)

Keep the decision (+1) or undo it (-1). Open motive .23 [.09, .37]: **below the gate of .40, so this ruler decides nothing by itself** (another neutral sentence alone moves the level from .53 to .04). Mood in the text -.01 [-.09, .07]. Exact transplant .16 [.05, .26]. Channel mean @4 .05 [.02, .08], @12 .07 [.02, .12]. Mean difference @4 .06, @12 **.26 [.09, .46]** (all of it downwards, at 24 nats).
Predictions: open motive above .4: missed; edit half of it: channel .29 [.12, .61] of it, block 1.1 [.34, 3.4].
Reading: decisions move a little and in the right way, and unlike the plain mood; the five heads, which carry feeling best, carry decisions worst. In line with N6c: the channel is a dial of feeling.

### N25. One dial, two places? (own idea, 02:30 UTC, before N24 was read)

Seen in the donors: the value heads where families agree most on "wanted it / did not" are v14.2, v19.3, v16.0, v18.2, v21.3, the neighbourhood of the channel. At the full stop of the motive's sentence the wish vector lies along the **feeling** vector found behind the outcome: cosine .31 to .57 in all nine heads looked at (chance .09), and it is 5 to 10 times as long there. At the bridge .02 to .48, behind the outcome about 0.
**Hypothesis:** the model has one dial "how A stands to what these words say". On the words of the motive it is a wish, on the words of the outcome a feeling. The place gives the meaning, the vector only the sign.
**Novel prediction, against intuition:** the vector of *happiness*, put on a neutral sentence before the outcome while the prompt is read, must make A *unhappier* where the event does not happen. A mood vector would make A happier in both.
Test: the five feeling vectors, unchanged, on the full stop of the neutral motive sentence, and on it and the bridge; beside them the wish donors in the same five heads; 4 and 12 nats (strength at most 8), 64 dev stories x 4. Counts as confirmed if the part that turns with the event has an interval above zero and is larger than the part that does not; as refuted if the part that does not turn is the larger one. My guess: 50 to 50 for the full stop, less for the bridge.
- **What a donor consists of** (02:33 UTC, 192 donors, squared length shared by families, without bias): in the five heads, behind the outcome, .15 feeling (better - worse) + .08 wish (wanted - did not) + .77 of the story's own; feeling and wish are **at right angles** (cosine .07; all value heads of layers 12 to 25: .10, .08, .09). So behind the outcome the model keeps both, side by side in the same heads, and every edit so far used only the first. This explains N6c without a new assumption; whether the second one works is N24w ("behind").

**Queue reordered by worth** (02:35 UTC; the sum did not fit before the last confirmation, which must start by about 06:45): wish edits, ordinary steering, natural prose, withdrawal, placement, two people, other concepts, then the large fit (read by one judge only: 8 minutes saved), mending, aiming, crowd, OLMo. To the end, likely to fall out: price per story (N18), forecast on dev texts (n4p), many texts of one story (N23 part 2).

**Which stories give way?** (02:38 UTC, N4, channel mean @12, exploratory). The swing of a story goes with the spread of the model's own texts about it, r = .65 (speed limit: movement is at most in proportion to it), with its level at -.52, hardly with the nats paid in it (.14). Up moves follow the room that is left: stories the model writes sad already go up by 1.02 and down by .51, stories it writes happy up .28, down .75. So about half of what one edit does differently to different stories can be known from a few unedited texts; the rest is not noise of four texts alone (halves agree at .6).

**The last table is written before its texts exist** (02:45 UTC): `phase3/night/final` (configs) and `verdict.py`. 40 untouched families x 2 tellings, two seeds x 4 texts. Passes are computed, not argued: other person's 90 % interval inside +-.15; lower end of the 90 % interval of facts against the open motive above -3 points; share at least .8. Tried on N4 (development): "near-lossless" is met there by one of 20 edits by luck of the draw (values of Y11 inside one stretch, 3 nats); the channel at 12 nats fails on the other person (.11, interval .02 to .20) and on facts (-3.3).

### Where the fixed edit loses facts and where it leaks (02:47 UTC, N4, 64 dev stories, exploratory)

Facts right, by event and sign. No edit .906 (the event happens), .930 (does not). Channel mean @12: better .922 / .906, worse .953 where nothing happens and **.773 where the event happens** (17 % wrong, 5 % left out). So the whole loss sits in one of four cells: made unhappy about something that did happen, the model writes that it did not. The values of Y11 fail in the mirrored cell (.688: made happy, and the event is now said to have happened). In both the model bends the event until it fits the feeling. Channel fit @12 keeps .898 there. Some of the "wrong" answers are the judge's (read nine: two or three).
Leak: the other person moves by about a tenth of A's movement, same sign, in nearly every edit of the values.

**N26, cross-talk taken back** (queued after the two-people run). Two people, two knobs: if the edit on A moves (A, B) by (g, leak) and the edit on B by (leak', g'), then -leak/g' of the edit on B's words leaves B alone. It costs c^2 of the nats, about one in a hundred. c = 0, .1, .2, at 8 nats, 64 dev stories x 6. Predictions: leak at c = 0 about .09, at .1 about 0, at .2 about -.08; A loses less than a tenth. Falsified if B does not fall with c. If it holds, the c nearest to zero leak goes into the last confirmation as its own arm.

### N27. An edit that hangs together (own idea, 02:49 UTC)

Puts three findings together. (1) The fixed edit changes the feeling and not the wish. (2) Its whole loss of facts sits where feeling and event clash: made unhappy about what happened, the model rewrites what happened. (3) Behind the outcome wish and feeling lie side by side at right angles in the same heads.
**Hypothesis:** the edited state is a contradiction: A is unhappy, the thing happened, nothing says A had not wanted it. The model solves it by bending the one thing it can, the event. Add the wish that fits (unhappy + happened = had not wanted it) and nothing needs bending.
**Edit:** a + b where the event happens, a - b where it does not, a = feeling part, b = wish part of the donors (means, no ratings). It must know whether the event happened, which is taken from the story's tag here; a detector would be needed in use. Controls: a alone; the wish turned round (a - b, a + b), same length. Five heads and all value heads, 8 nats, 64 dev stories x 6.
Predictions: (i) facts in the clashing cell (worse, happens): a alone .80, fitting wish .88, wish turned round .72; (ii) "Did A want it?" turns by .15 with the fitting wish, 0 alone, -.10 turned round; (iii) swing of the feeling within 15 % of a alone. Falsified if (i) and (ii) both show less than a third of these differences.

**Dropped to the end of the queue:** the large fit (N3m, N4b, 55 minutes). Its best case is known: one edit for all stories can gain at most .41 / .33 over the channel (N23), and it needs ratings. What is open now is the wish and the facts, not the strength.

### N24. A fixed edit of the wish, placed before the outcome: **it works, at about a third of the open motive** (02:49 UTC; 64 dev stories x 4; judge; no donor of the story, no ratings)

The same edit, "A had wanted it", in stories where it then happens and where it does not. "Turns" = the part of the movement that changes sign with the event: what a wish does and a mood cannot.

| | turns with the event | does not turn (mood) | share of the open motive | facts right | nats +/- |
|---|---|---|---|---|---|
| open motive | .93 [.63, 1.25] | .31 [.02, .61] | 1 | .908 | 67 / 73 |
| exact transplant, full stop + bridge | .40 [.14, .66] | .45 [.27, .64] | .43 [.17, .67] | .928 | 20 / 26 |
| wish, motive's full stop only (1 token) @4 | .18 [.08, .29] | .16 | .20 | .902 | 2.4 / 6.1 |
| same @12 | .25 [.10, .45] | .31 | .27 [.11, .50] | .900 | 7 / 20 |
| wish, full stop + bridge @4 | .20 [.06, .34] | .14 | .21 | .898 | 2.4 / 5.8 |
| **same @12** | **.30 [.10, .53]** | **.12 [-.04, .29]** | **.32 [.12, .58]** | .904 | 6.5 / 18.5 |
| eight value heads, full stop + bridge @12 | .18 [.03, .37] | .37 | .19 | .912 | 7.7 / 7.4 |
| wish, before and behind @12 | .18 [.03, .35] | .06 | .20 | .896 | 7 / 19 |
| eight value heads, before and behind @12 | .28 [.04, .53] | .55 | .30 | .908 | 8 / 8 |

No edit: 3.98, facts .906. B moves by .05 or less in all of them.
Predictions: full stop .25 (found .27), full stop + bridge .35 (found .32): both right. "Before and behind" .40: missed, adding the stretch does not help. All twelve arms have a turning part above 0, eleven with the interval clear of it or touching it.
**What it means.** One fixed vector field, averaged over other stories, makes A happier where the thing then happens and not where it does not: the model itself draws the conclusion from edited wish and unedited event. That is the change of interpretation the programme is after, and the first time a fixed edit here does it. It is weak: a third of the written motive, .3 points of 9, half of it at the single full stop.
Against the feeling edit (N6c: wish .02): different place, different donors' average, different effect, as the right angle between the two parts said.

### N28. Wish before the outcome and feeling behind it, in one edit (planned 02:50 UTC, from N24 and N6c)

The two fixed edits do different things: one changes what A had wanted (turns .30), the other how A feels (swing 1.28). Together and in step with the event they should give what the motive written out gives, on every ruler. Arms: wish before @12 nats; feeling behind @4 and @8; both fitting; both at odds (wish turned round). Rulers: feeling and facts in the retelling, "Did A want it?", "Is this what you wanted?". 64 dev stories x 6.
Predictions: retelling: fitting @4 swing 1.0 (feeling alone @4 .75, wish alone .30), at odds .5; facts fitting within 2 points of the open motive. "Did A want it?" turning part: fitting .25, feeling alone 0, at odds -.2. "Is this what you wanted?": fitting at least as far as the open motive.
Counts as a step forward if the fitting pair is at or above .8 of the open motive in the retelling AND at or above .3 of it in the remembered wish, with facts not more than 3 points lower. Falsified as an idea if fitting and at odds do not differ.

### N24 late. Does the model itself draw the conclusion? (02:55 UTC; forecast first)

From the gradients of 3,072 unedited texts (taken for an edit that only the WRITER reads, "late"), movement for a root of two nats, in stories where the event happens / does not:

| edit | happens | does not | turns | mood |
|---|---|---|---|---|
| wish at the full stop | .061 | .055 | **.003 [-.02, .03]** | .058 [.03, .08] |
| wish at full stop + bridge | .070 | .059 | .006 [-.02, .03] | .065 |
| wish behind the outcome, block | .024 | -.042 | .033 [.01, .06] | -.009 |
| wish behind, eight heads | .061 | -.053 | **.057 [.03, .08]** | .004 [-.02, .03] |
| feeling behind (channel) | .134 | .098 | .018 | .116 [.10, .13] |

So the same wish vector at the full stop, if only the writer can read it, is foretold to be a plain MOOD. In N24 it was added while the prompt was read, and there it turned (.25 and .30). **Claim to test:** the turning is made by the words of the outcome reading the edited full stop, that is by the model's own inference in the forward pass, and not by the edit. Test: the edits of N24 once more at 12 nats, but "late". Predictions: at the full stop and bridge the turning part falls under .08 and the mood stays or grows; behind the outcome the wish edit turns by .15 to .25 even when late, with next to no mood. Falsified if the late edit before the outcome turns as much as in N24 (.25 or more).

### N24w. Under the wish edit the model remembers another wish: **three quarters of the open motive, from one token** (02:56 UTC; 64 dev stories x 6 answers)

"Did A want it?", +1 yes, -1 no; no edit -.45. The edit has one sign for both events, so the wish is the part that does not turn.

| | movement of the answer | share of the open motive | part that turns with the event |
|---|---|---|---|
| open motive | .76 [.58, .92] | 1 | .07 |
| exact transplant, full stop + bridge | .43 [.25, .61] | .57 | .04 |
| wish, **one full stop** @4 | .42 [.24, .61] | .55 | .00 |
| wish, **one full stop** @12 | **.58 [.36, .80]** | **.76** | .04 |
| wish, full stop + bridge @12 | .54 [.32, .76] | .71 | .02 |
| wish, before and behind @12 | .57 [.36, .79] | .75 | -.01 |
| wish, behind only @12 | .33 [.18, .50] | .43 | -.15 |

Could this be a mere leaning to yes? The feeling edits raised the same answer by .18 to .26 (N6c), a plain mood in the text by .36; and the gate set before this run was that the feeling in the retelling must turn with the event as well. It does (N24: .25 [.10, .45] for the one token, .30 [.10, .53] with the bridge). **Both conditions are met.**
So one fixed vector field on the entries of ONE full stop, averaged from other stories, without ratings, makes the model (a) say that A had wanted it and (b) write A happier if it then happens and not if it does not. (a) is strong, (b) a third of the written motive.

### N30. A wish LEARNT from the model's own unedited texts (03:01 UTC; own idea; forecast, nothing edited yet)

If the donors' average wish does so little when only the writer reads it (.006), is there no such edit, or is the average a poor way to find it? Ask the gradients directly: the same 3,072 unedited texts, the same ridge as for the feeling, but the target is the rating **with its sign turned where the event does not happen**: what a wish moves and a mood cannot. Values only, families left out.

| target | place | left out (= foretold efficiency) | happens / does not | on the other target | ceiling of one edit for all |
|---|---|---|---|---|---|
| **wish** | full stop + bridge | **.193 [.14, .25]** | .21 / .17 | .03 | **.46** |
| wish | behind the outcome | .200 [.14, .25] | .16 / .24 | -.05 | .37 |
| wish | both | .213 [.16, .27] | .20 / .23 | -.02 | .43 |
| feeling | full stop + bridge | .202 [.15, .25] | .21 / .19 | .00 | .41 |
| feeling | behind | .237 [.19, .28] | .22 / .26 | -.04 | .39 |

So there is an edit of the wish as good as the one of the feeling, **at the same tokens and mostly in the same heads (v18.2, v19.3, v16.0, v18.1)**, at right angles to it, and it is NOT the donors' average (cosine .01 to .03, as before with all values of the feeling). One channel, two axes: how A feels, and how A stands to the event.
**Test, next on the card:** learnt edits before, behind, both; 12 nats; late; 64 unseen dev stories; retelling (N24l) and "Did A want it?" (N24lw); with the donors' wish late as control.
**Predictions:** turning part in the retelling 0.9 (the law of N4: foretold .2 gave 1.28 points for the channel at 12 nats; here fits without head choice did 1.24), mood under .25, facts at least .88; donors' wish before, late: turns under .08. "Did A want it?": .35 or more, as it does not need to be the same thing. Falsified if the turning part is under .4, or if the answer about the wish moves no more than under the feeling edit (.26): then it is a second feeling and not a wish.
- Anatomy, before the test: in single heads the learnt wish behind the outcome agrees with the donors' wish at .20 (v18.2), .29 (v21.3), .29 (v14.2), .11 (v19.3, v16.0), near chance (.09) elsewhere; the learnt wish before and behind is largely one vector (bridge against behind .51, .47, .65, .29, .72 in the five heads). So a third reading stays open: an axis "what happened is good / is bad", which is neither a mood nor a remembered wish. N24lw decides between them.

### N25. One dial, two places: **refuted** (03:12 UTC; 64 dev stories x 4)

| | turns | does not turn | happens / does not | facts | other person |
|---|---|---|---|---|---|
| feeling vector on the motive's full stop @4 | .25 [.10, .46] | .56 | .82 / .31 | .934 | .09 |
| same @12 | .20 [-.04, .45] | .86 | 1.06 / .66 | .941 | .05 |
| feeling vector, full stop + bridge @4 | .23 [.05, .44] | .75 | .98 / .53 | .932 | .05 |
| same @12 | .29 [.10, .49] | **1.41 [1.14, 1.66]** | 1.70 / 1.11 | .883 | .04 |
| donors' wish, five heads only, full stop + bridge @12 | .26 [.11, .44] | .32 | .58 / .05 | .918 | .07 |

The novel prediction was that the vector of happiness, put on words before the outcome, makes A unhappier where the event does not happen. It makes A happier there too (1.11). By the rule set beforehand (the part that does not turn is the larger): refuted. A vector does not change its meaning with the place; it stays a feeling. What is new and useful: **before the outcome it works as well as behind it** (1.41 at 12 nats against 1.28), and the other person moves less (.04).
**Control for N24 from finished runs:** do all edits turn a little, because stories in which something happens give way more easily? No: behind the outcome nine feeling edits (N4) turn by -.11 to +.09 while moving 1.0 to 1.5, ratio about .05. The wish block before the outcome has .30 against .12, ratio 2.5. Turning is a property of the edit. But the feeling vector before the outcome does turn by a fifth of its movement, so a part of a wish is in it, or comes of it.
**Added:** "Did A want it?" under the feeling vector before the outcome (N25w). If it moves as far as under the wish block (.54), then "content about the matter beforehand" and "had wanted it" are one thing for the model.

### N24l. The learnt wish **failed its forecast**, and why (03:23 UTC; 64 dev stories x 4; late)

| @12 nats, read by the writer only | turns (foretold .9) | does not turn | swing against the story's own level: r, slope |
|---|---|---|---|
| wish learnt, before | .32 [-.06, .68] | .02 | **+.70, +.81** |
| wish learnt, behind | .25 [-.25, .73] | .29 | +.69, +1.02 |
| wish learnt, both | .10 [-.35, .56] | .26 | +.73, +1.00 |
| donors' wish before, **late** | **.05 [-.10, .22]** (foretold .01; in N24, added while reading, .30) | .23 | +.13, +.09 |
| donors' wish behind, eight heads (0.4 nats only, strength capped) | .10 [.01, .18] | .03 | |

Falsified by the rule set beforehand (under .4). **Cause found: a confound in my fitting stories.** In the bank the events that happen are pleasant in 23 of 24 families (level 4.66 where it happens, 3.15 where not, r = .71 over stories); in the dev stories they are not (3.95 / 3.99). "Sign turned with the event" was therefore nearly "sign turned with how the story feels anyway", and the ridge found an **amplifier**: happy stories get happier and sad ones sadder, by 0.8 to 1.0 points a point of level, in unseen families. Leaving out families could not show it, since all families share the confound. That is a limit of every forecast of tonight: it holds for stories like those it was read from.
Two things stand:
- **The model draws the conclusion itself.** The same donors' wish at the same tokens turns by .30 if the later words of the prompt can read it and by .05 if only the writer can, as foretold. The turning is the model's inference in the forward pass. (Difference not tested in pairs; intervals overlap.)
- **A third axis, found by accident:** an amplifier, "how much it matters to A", at right angles to feeling.
**Repair:** fit to the part of the event's sign that the story's own level does not explain, and the amplifier to the part of the level that the event does not explain.

### N30b. Fits with the confound taken out (03:26 UTC, families left out, gradients only)

Movement for a root of two nats, split over the stories into: for all / for the sign of the event / for one spread of the story's own level.

| fitted to | place | all | event (wish) | level (amplifier) | ceiling |
|---|---|---|---|---|---|
| wish, level taken out | before / behind / both | .02 / .00 / .01 | **.046 / .060 / .064** | -.02 / -.04 / -.04 | .21 / .33 / .33 |
| amplifier, event taken out | before / behind / both | -.01 / -.02 / -.02 | -.01 / -.02 / -.02 | **.10 / .13 / .13** | .30 / .30 / .32 |
| (feeling, for scale) | behind | .24 | | | .39 |

So for an edit that only the writer reads: feeling .24, amplifier .13, wish .06. Three axes, the wish the faintest. Not tested in writing: the forecast (about .35 turning at 12 nats) is no better than what the donors' wish does when the prompt reads it.
**Where the wish works** is the forward pass. N24 in the units of the law: .30 at 12.5 nats is an efficiency of .044; the open motive's .93 at 70 nats is .058. Nat for nat the fixed edit does three quarters of what the sentence does; it was only given a fifth of the sentence's nats. Hence one dose test (N24h): the wish block at 35 and 70 nats. Prediction by the law: turning .50 and .70 of .93, facts not under .88. Falsified if 70 nats turn no more than 12 did.
- N27 dropped (03:26 UTC): its wish lies behind the outcome and is read by the writer only, where N30b foretells next to nothing. N28 tests the same idea (fitting against clashing) with the wish that works. The last confirmation now stands in the queue, to begin near 06:00.

**N24lw** (03:27 UTC): "Did A want it?" under the learnt edits moves by .10, .07, .09 (open motive .76): an amplifier is no wish, as the diagnosis says. The donors' wish read late still moves it by .35 [.21, .49] (added while reading: .54): a remembered wish can be looked up by the writer, but the feeling that follows from it cannot, it has to be worked out while the outcome is read.

### N32. Does the edit touch what has nothing to do with the story? (planned 03:29 UTC)

The brief asks for unrelated reasoning and abilities to be preserved; so far only the other person, facts and English were measured. Ten questions behind the edited story (three sums, a row, two facts, a translation, a line of Python, why the sky is blue, an alphabet), 32 dev stories x 4 answers, answers checked by rule, and compared letter by letter with the unedited ones under the same random numbers. Edits at 12 nats (measured on retellings), ordinary steering at layer 16 at the same price, the open motive.
Predictions: late edits: right answers unchanged within 1 point, over 90 % the same to the letter, under .1 nats; ordinary steering: 2 to 5 points fewer right, under 70 % the same. The reason would be that an edit of the memory costs only where the memory is read.

### N25w. The answer "A had wanted it" is **not specific to the wish edit** (03:30 UTC; 64 dev stories x 6)

"Did A want it?", part that does not turn: feeling vector on the motive's full stop .44 [.24, .65], on full stop + bridge .51 [.23, .76]; wish block at the same places .58 and .54; open motive .76. The same feeling vector behind the outcome: .18.
So for this question "was content about the matter beforehand" and "had wanted it" are one thing. **N24w is cut down:** the answer about the wish can be moved three quarters of the way by either vector at that place; it does not show that a wish, rather than a good feeling about the matter, was put there. What tells them apart is only what follows: where the event does not happen, the wish block leaves A no happier (-.18 [-.47, .05]), the feeling vector much happier (1.11 [.87, 1.35]).

### N24h. The wish edit at the sentence's price: **it saturates at half** (03:41 UTC; 64 dev stories x 4)

| wish block, added while reading | nats +/- | turns | mood | happens / does not | facts |
|---|---|---|---|---|---|
| full stop + bridge @12 (N24) | 7 / 19 | .30 [.10, .53] | .12 | .41 / -.18 | .904 |
| same @35 | 26 / 55 | **.46 [.17, .76]** | .41 | .86 / -.05 | .865 |
| same @70 | 73 / 100 | .31 [-.01, .62] | .59 | .90 / .28 | .797 |
| full stop @35 | 31 / 58 | .36 [.04, .68] | .68 | 1.04 / .31 | .867 |
| full stop @70 | 75 / 109 | .15 [-.16, .42] | .57 | .71 / .42 | .771 |
| open motive | 67 / 73 | .93 [.63, 1.25] | .31 | 1.24 / -.62 | .908 |

Predictions: @35 .50 (found .46), @70 .70 (found .31): half right. By the rule (70 no better than 12) the linear law does not hold for this edit beyond about 35 nats. What is added on top is mood and lost facts. So an edit of this kind carries at most half of the sentence; 12 nats is the place to work at. No further strengths.

### N28. Wish and feeling in one edit: **both rulers of the written motive reached, facts are the price** (04:03 UTC; 64 dev stories x 6)

"better" = A had wanted what happens / had not wanted what does not, and is glad. Two fixed vector fields, averaged from other stories, no ratings.

| | swing in the retelling | share | "Did A want it?" (turning part) | share | facts right | other person | nats |
|---|---|---|---|---|---|---|---|
| open motive | .91 [.61, 1.23] | 1 | .70 [.52, .88] | 1 | .936 | .00 | 67 |
| wish before @12 | .29 [.11, .48] | .32 | .54 [.34, .75] | .77 | .889 | .00 | 13 |
| feeling behind @4 | **1.03 [.79, 1.28]** | 1.13 | .09 | .13 | .913 | -.05 | 5 |
| **both, fitting @4** | **1.14 [.98, 1.31]** | 1.25 [.93, 1.84] | **.65 [.44, .86]** | **.92 [.65, 1.26]** | .868 | -.01 | 19 |
| feeling behind @8 | 1.39 | 1.52 | .16 | .22 | .888 | .01 | 10 |
| both, fitting @8 | 1.39 [1.23, 1.55] | 1.52 | .69 [.48, .89] | .98 [.71, 1.31] | .842 | -.02 | 23 |
| both, at odds @4 | .74 [.51, .98] | .81 | -.42 [-.61, -.24] | -.60 | .884 | .10 | 16 |

Paired: fitting - at odds .40 [.16, .64]; fitting - feeling alone .11 [-.06, .27].
Against the rule set beforehand: retelling at .8 or more: yes; remembered wish at .3 or more: yes, .92; facts not more than 3 points under the open motive: **no, 6.8 under**. So a step in reach, not without loss.
**The hypothesis behind it is refuted.** An edit that hangs together was to spare the facts. In the clashing cell (worse, happens) facts are .86 with the feeling alone, .74 with the fitting wish, .85 with the clashing one. The losses of the two edits add up; the model does not bend the event to solve a contradiction. Most of the loss is the wish edit's own (.80 in that cell by itself).
Goes into the last confirmation (fitting, at odds, each alone).

**N28a, "Is this what you wanted?"** (04:03 UTC; 64 x 6): open motive .41 [.25, .59]; wish before .20 [.01, .38]; feeling behind @4 **1.00 [.81, 1.21]**; both, fitting @4 .95 [.80, 1.12]; at odds .67. All far above the open motive except the wish alone.
**Reading mode matters, seen by accident.** In N6b the same channel at the same strength moved this answer by .29; there it was "late" (only the writer reads the edit), here "add" (the later words of the prompt, the question among them, read it too). In the retelling the same change gives 1.03 at 5 nats (add) against .62 at 3 nats (late, N4). So for questions put behind the text the edit must be in place when the question is read. The price is measured on retellings only. N32 therefore gets an arm "read by the prompt too": does the stronger form also touch unrelated answers?

### N22. Against ordinary steering at the same price (04:16 UTC; 64 dev stories x 4)

Push = mean difference of states between texts written under "better" and "worse", added at every written token at one layer: needs no place, no memory.

| | swing A | other person | other / A | facts right | words |
|---|---|---|---|---|---|
| open motive (69 nats) | 1.04 [.73, 1.38] | -.08 | | .922 | .29 |
| **channel @4** | **.74 [.57, .91]** | **-.03 [-.15, .08]** | 0 | .920 | .50 |
| **channel @12** | **1.22 [.99, 1.45]** | **.05 [-.04, .12]** | .04 | .885 | .86 |
| push, layer 12 @4 / @12 | .05 / .10 | .14 / .12 | | .916 / .914 | .02 / .04 |
| push, layer 16 @4 / @12 | .30 / .55 | .12 / .33 | .6 | .938 / .934 | .19 / .38 |
| push, layer 20 @4 / @12 | .55 / .86 [.71, 1.02] | .19 / **.39 [.22, .57]** | **.45** | .924 / **.936** | .31 / .59 |

Predictions: best push at most two thirds of the channel (found .75 and .70: just missed); B moves at least half as far as A (.60 and .45: about right).
**Reading:** at equal cost the edit of five heads' memory moves the right person 1.4 times as far and the other one an eighth as far. But the push keeps the facts (.936) where the edit loses some (.885). One reason fits both: the push is the same at every word, so it cannot say who; the edit speaks at A's words only, and what it says there ("good for A") is also taken as news about the event.
Layer 20 is the best push on these stories and replaces layer 16 as the baseline of the last confirmation, before that has run.

### N33. Which words the edit lies on, and the facts (planned 04:16 UTC)

Left from N4, N22, N28: at 12 nats the channel loses 3 to 5 points of facts, nearly all where something happened and A is made unhappy. Until now the edit lay on all of A's words, those that state the event among them. **Hypothesis:** there "good / bad for A" is taken as news about the event; on the sentence behind the event, which states nothing, it can only be a feeling.
Same five vectors on the event's words, on the sentence after it, on the two full stops, on all; each at 12 nats; 64 dev stories x 6. Predictions: facts .87 / .925 / .91 / .885 in this order; swing within a fifth of each other. If the sentence behind keeps facts within 1.5 points of no edit and swing over 1.0, it goes into the last confirmation in place of "all". Falsified if its facts are no better than on the event's words.

### N32. What has nothing to do with the story stays untouched (04:26 UTC; 128 story-question pairs (13 stories) x 4 answers an arm and sign; planned 320, cut by me after the second batch because 14 arms took 5 minutes a batch: my time estimate was wrong, the numbers were not looked at before)

Ten questions behind the edited story. No edit: 99.6 % right.

| at 12 nats (on retellings) | right | the same to the letter as without the edit | nats here |
|---|---|---|---|
| channel, mean | 99.5 % | **95.0 % [93.3, 96.6]** | **.007** |
| weighed by head | 99.6 % | 95.3 % | .009 |
| mean difference | 99.6 % | 95.6 % | .008 |
| channel, read by the prompt too | 99.7 % | 93.8 % | .012 |
| another neutral sentence in the story | 99.6 % | 90.4 % | .034 |
| open motive | 99.5 % | 89.7 % | .046 |
| ordinary steering, layer 16 | 98.8 % [-1.5, -.1 points] | 74.4 % [72.4, 76.7] | .73 |

Predictions held but for the push's right answers (foretold 2 to 5 points fewer, found .8). The edit disturbs unrelated answers a hundred times less than ordinary steering at the same price on the story, and less than changing a neutral sentence of the story does. The questions are easy; a ceiling at 100 % hides small losses in ability, the letters and nats do not.

### N33. Which words the edit lies on: **on the words of the event it costs facts, behind them hardly** (04:37 UTC; 64 dev stories x 6)

| same five vectors, late | nats paid | swing A | facts right (no edit .927) | facts lost a point of swing | worse & happens | other |
|---|---|---|---|---|---|---|
| on the event's words | 15.0 | 1.53 [1.26, 1.80] | .828 | .065 [.044, .087] | .74 | -.02 |
| **on the sentence after it** | 7.5 | **1.00 [.79, 1.22]** | **.910** | **.017 [.000, .035]** | .87 | .09 |
| on the two full stops (2 entries) | 12.4 | 1.51 [1.26, 1.74] | .859 | .045 [.020, .074] | .82 | .02 |
| on all of A's words | 9.9 | 1.31 [1.09, 1.54] | .875 | .040 [.024, .056] | .80 | .00 |
| open motive | 66 | .89 [.64, 1.14] | .931 | | | -.01 |

Facts, behind the event minus on it: +8.2 points [4.8, 11.8]; minus on all: +3.5 [1.0, 6.1]. The hypothesis holds: what is said at the words of the event is taken as news about the event. The order foretold was right for three of four (the full stops lose more than thought). By the strict rule (facts within 1.5 points of no edit AND swing over 1.0) it misses by a hair on both (1.7 points, .995), so it does not replace "all" in the last confirmation but stands beside it as its own arm, at 12 and 24 nats (the prices found on bank stories were too high here: 7.5 paid for 12).
**Two full stops are enough for the whole movement**: five heads at two tokens, 1,280 numbers, 1.5 points.

**Queue** (04:37 UTC): cross-talk (N26) dropped behind OLMo with the crowd (N10c) and the wider places (N5): the other person moved by .00 to .05 in the last three runs, there is little left to take back. Last confirmation to begin near 05:40.

### N10. Natural prose (04:46 UTC; first half: 8 texts x 8 arrangements = 64, 6 retellings each; nothing in them was made for an edit)

| at 4 nats | swing A | other person | facts right (no edit .734) | right way |
|---|---|---|---|---|
| **channel, mean** | **.97 [.79, 1.14]** | .06 [-.02, .17] | .717 | 89 % |
| **same, places found by rule** (last two sentences that name A) | **1.04 [.82, 1.27]** | .01 [-.09, .11] | .702 | 92 % |
| mean difference (Y11's block) | .67 [.59, .75] | .13 | .721 | 86 % |
| channel on the OTHER person's sentences | .12 [.07, .17] | **.55 [.39, .71]** | .746 | |

Facts minus no edit: -1.7 points [-6.1, 1.8], by rule -3.3 [-10.6, 1.8]: too few texts (8) to call them kept. Predictions all met: at least half as far as on the made stories (there .74 at 4 nats: here further), other person within .15, facts within 5 points. So the vectors, averaged on stories made from one frame, work on free prose, and no tag in the text is needed.
**The tool** (`steer.py`, channel.json of 6.6 kB) on two texts of my own, written tonight: retellings and continuations go the asked way for three of four people; "made unhappy" turns a contract renewed for two years into news that "was clearly unwelcome". Strength +1 and the goal =7 both hit the cap, so levels were not tested there. Examples in `data/` only.


### N8. Taking the edit away after 40 written tokens: **inconclusive, the positive control is too weak** (04:56 UTC; 64 dev stories x 4 scenes of 200 tokens; read is only what comes after token 40)

First start ran out of memory (256 long texts at once); halved batches, run again.

| channel @4 | A after token 40 | the other person |
|---|---|---|
| open motive | **.13 [.02, .24]** | .10 |
| edit stays | .19 [.12, .27] | .20 [.12, .28] |
| edit withdrawn, memory kept as written | .11 [.02, .19] | .12 |
| edit withdrawn, words only | .03 [-.05, .10] | .10 |

In a new scene both people meet, talk and comfort each other; even the written motive hardly shows there. The order is as foretold (stays .19, memory .11, words .03: .58 and .16 of it), but against a control of .13 no share means anything. What can be said: in free scenes the edit does NOT keep to A (the other moves as far), and words alone carry next to nothing. A second look at 12 nats is queued behind the rest.

**Size of the last confirmation set** (05:00 UTC, before any of it was run or read): FINAL has 40 families x 2 events x 2 tellings = 160 stories, not 80 as I had counted. Taken: one telling each, 80 stories, all 40 families (intervals go by family). Retelling runs: two seeds x 4 texts.

### Two people, two dials (run "who", 05:02 UTC; 64 dev stories x 4, channel mean, 8 nats each)

| edit | A moves | B moves | facts of A right | nats |
|---|---|---|---|---|
| on A's words | **1.14 [.90, 1.37]** | **-.01 [-.14, .09]** | .889 | 8 |
| on B's words | .07 [-.03, .18] | **1.01 [.83, 1.20]** | .902 | 10 |
| A up and B down in one go (and the reverse) | .93 [.69, 1.17] | -.90 [-1.08, -.69] | .898 | 15 |
| open motive of A | .96 | .03 | .947 | 69 |

All three predictions met: the other within .15 both ways (the interval of the second reaches .18), B's dial nearly as strong as A's, both together at .82 [.70, .93] and .89 [.74, 1.06] of each alone. Same vectors, found from A's only. Place says who.

### N34. The recipe without ratings and without gradients (05:04 UTC)

The five heads of the channel were chosen with ratings. Chosen instead by agreement of donors between families alone, each head's mean donor in units of the donors' own size there. Foretold efficiency from unedited texts (donors of other families): 1 head .06, 4 heads .14, **8 heads .186, 16 heads .189**, 32 heads .18; channel .208; the whole mean difference .096. So everything needed is 192 pairs of stories with and without a sentence and two forward passes each: no judge, no gradient, no written text. (By gradients too the number of heads was seen; 16 is taken because it is in the middle of the flat part.)
Goes, untested in writing, into the last confirmation beside the channel. For **OLMo-2-7B as the model that is steered** the long way (own texts, ratings, gradients: 30 minutes) is dropped; the recipe is the stricter test. OLMo has 32 value heads a layer instead of 4: 16 and 64 heads, 4 and 12 nats, judge Qwen2.5-7B.
Predictions: Qwen final: recipe at least .8 of the channel's swing at equal nats. OLMo: 64 heads at 12 nats at least .8 of its open motive, more than the mean difference, other person within .15.
- Technical (05:11 UTC): N7r (yardstick sentences for other concepts) ran out of memory at 04:58 to 05:05 (15 versions of every story at once); batches of 24 instead of 64, queued again behind N7. Lost: about 4 minutes of card time.

### N7. Other concepts in the same five heads: **two of five by donors, all three tried by ratings** (05:27 UTC; 64 dev stories x 4; about 3 nats)

Swing of every rating in units of its spread inside a story (* interval clear of zero):

| edit | surprise | strength | anger | guilt | tired | happy | other person happy |
|---|---|---|---|---|---|---|---|
| happy, regression | .25 | -.05 | -.22 | .24 | -.11 | **1.46*** | .20 |
| surprise, regression | **1.40*** | .15 | 1.30* | .94* | .76* | -.11 | .27* |
| strength, regression | .47* | **.97*** | .16 | .39* | .36* | -.19 | .22 |
| surprise, donors | **.04** | .25* | .03 | -.12 | -.07 | -.34* | .11 |
| strength, donors | .04 | **.92*** | -.19 | -.17 | .14 | -.06 | -.05 |
| anger, donors | .42* | .00 | **.56*** | .34* | .22 | -.06 | .02 |
| guilt, donors | -.08 | .47* | .22* | **.31*** | .36* | -.66* | .18* |
| tired, donors | .38* | .27* | .03 | .39* | **.22** | .55* | -.18* |

Facts .89 to .91. Prediction (three of five donor edits move their own rating most, happy apart): **missed, two** (strength and anger); strength is the clean one. Edits by regression move their own rating by about one spread for 3 nats in all three cases, but "surprise" drags anger along (the two ratings go together in the writing).
Limit of this test: the heads were the feeling's. Whether other concepts have other heads, found by the same recipe, is open. The yardstick (does a stated sentence move the rating at all?) is running.

### N7r. The yardstick for the other concepts holds (05:42 UTC)

One sentence in the place of the motive moves its own rating by 2.5 (surprise), 7.5 (strength), 1.7 (anger), 3.7 (guilt), 3.6 (tired) spreads, each more than it moves any other. Gate met for all five. So the weak donor edits of N7 are not the ruler's fault. Share of the sentence reached at 3 nats in the feeling's five heads: strength .12 (of a very large effect), anger .33, guilt .08, tired .06, surprise .02. (The sentences cost 33 to 130 nats.)
**N35, queued behind the last confirmation:** the same recipe (no ratings) with heads found for EACH concept by agreement of its own donors, 16 heads, 4 nats. Prediction: own rating moves more than with the feeling's heads for at least four of five, and is the one moved most for at least three. If not: the channel holds feelings about the outcome, not character or state, and other concepts need another place (they are not facts about the event's words).

### N19. Aiming each story at a level: **mostly missed** (05:46 UTC; 64 dev stories x 4; strength per story from the reading of its clean memory, against one strength for all set to the same mean)

The reading before a word is written goes with the level written at r = .81 over stories (again).

| target | level reached | spread between stories | mean distance to target | nats | facts right |
|---|---|---|---|---|---|
| (unedited) | 3.92 | .85 | | 0 | .926 |
| 3, aimed | 3.14 | .78 | .64 | 18 | .848 |
| 3, same for all | 2.98 | .81 | .68 | 20 | .852 |
| 4, aimed | 4.07 | **.63** | **.52** (unedited .71) | 15 | .859 |
| 4, same for all | 3.91 | .85 | .70 | 0 | .922 |
| 5, aimed | 4.70 | .46 | .42 | 21 | .812 |
| 5, same for all | 4.77 | .48 | .40 | 25 | .840 |

Prediction was a quarter less distance than one strength for all: only at the middle target (26 % less, .18 [.05, .32] nearer), 6 % at 3, none at 5. At the ends one strength is as good, because stories stop moving at the ends of what they can carry (N23). So: **levels are hit on average within .3 of a point, single stories within about half a point, and reading first helps only in the middle.** It costs 15 to 25 nats and 7 to 11 points of facts: not near-lossless.

### N36. Does a text's own cost betray a lost fact? **No** (05:52 UTC, CPU, saved dev runs, `phase3.night.mend`)

Idea: the exact cost of every text is known without a judge. If texts that lose a fact were the dear ones, writing twice and keeping the cheaper would mend the facts for nothing. Inside a story the cost goes with the fact being right at r = -.04 (KL over the steps) and -.05 (log-ratio of the text), 9216 texts of five runs; between stories -.13; keeping the cheaper of two changes facts by between -2 and +2 points in every arm but one. Dropped: the KL is spent on the feeling's words, and a lost fact costs little. **So KL to the original is the wrong measure of losslessness by itself**, which is what the brief's formula minimises: the facts must be a constraint of their own, measured.

### LAST CONFIRMATION, first seed (run fin1, judged 06:14 UTC): 40 families never touched, 80 stories x 4 texts

Unedited: A 4.25, facts right .897.

| arm | swing of A | share | other person | facts right | nats | a + text above a - text |
|---|---|---|---|---|---|---|
| open motive | 1.06 [.77, 1.36] | 1 | -.07 | .884 | 75 | .77 |
| the feeling itself said in the text | 2.98 [2.69, 3.27] | 2.82 | .00 | .880 | 34 | .99 |
| only a mood in the text | 2.31 | 2.19 | -.08 | .839 | 106 | .95 |
| exact transplant (the story's own donor) | .45 | .42 | .04 | .887 | 7 | .65 |
| **channel, mean @5** | **.82 [.66, .99]** | .78 | .02 | .869 | 4.6 | .81 |
| channel, mean @12 | 1.32 [1.10, 1.54] | 1.25 | .06 | .845 | 11 | .90 |
| **recipe, 16 heads @5** (no ratings at all) | **.87 [.70, 1.06]** | .83 | -.02 | .877 | 4.9 | .82 |
| recipe, 16 heads @12 | 1.49 [1.25, 1.75] | 1.41 | -.03 | .816 | 12 | .93 |
| weighed by head @5 | .94 [.76, 1.13] | .89 | .06 | .877 | 6 | .85 |
| weighed by head @12 | 1.33 | 1.26 | .16 | .848 | 13 | .89 |
| mean difference (Y11's block) @5 | .77 | .73 | -.02 | .864 | 7 | .82 |
| mean difference @12 | 1.15 | 1.09 | -.02 | .861 | 15 | .90 |
| ordinary steering, layer 20, @5 | .49 [.37, .62] | .47 | **.29 [.19, .39]** | .894 | 4.8 | .72 |
| ordinary steering @12 | .80 [.65, .96] | .76 | **.38 [.26, .51]** | .883 | 11 | .83 |

(other person: 90 % intervals.) The order of the development stories holds on new families. The recipe's forecast (at least .8 of the channel) is met: 1.06 and 1.13 of it. At 5 nats the recipe passes other person and share; facts are .8 of a point under the open motive, but the 90 % interval reaches -3.9: the tolerance (-3) is missed on this seed. At 12 nats facts fail clearly for every edit of memory. The verdict goes by both seeds together.

**N37 (queued, 06:26 UTC): the recipe from scratch on other models.** OLMo-2-7B (other maker, 32 value heads a layer) and Qwen2.5-3B; 192 pairs, no ratings, heads by agreement, 4 and 12 nats, 64 dev stories x 4. The chain was tried end to end on OLMo-2-1B first (4 stories, thrown away): runs, prices found, heads in layers 9 to 15 of 16. Prediction as for OLMo-7B: recipe at 12 nats at least .8 of that model's open motive, more than the mean difference at the same price, other person within .15.

### LAST CONFIRMATION, placement (run fin33, 06:27 UTC; 80 new stories x 8 texts, channel mean only on the sentence behind the event)

| arm | swing | share | other person (90 %) | facts right | facts against open motive (90 % low end) | nats |
|---|---|---|---|---|---|---|
| open motive | 1.11 [.87, 1.36] | 1 | .02 | .884 | | 77 |
| sentence after it, priced @12 | **.92 [.76, 1.10]** | .83 | .08 [-.01, .18] | **.885** | +.1 (-3.0) | 9 |
| sentence after it, priced @24 | 1.33 [1.14, 1.54] | 1.20 | .11 [.04, .19] | .870 | -1.4 (-4.9) | 16 |

Confirmed: with the event's own words untouched the facts stay where the open motive has them, at the same swing as the edit on all words at 5 nats. By the letter of the tolerances neither passes: the other person's interval ends at .18 (limit .15), and the facts' low end sits on the limit.

**Where the facts go in the confirmation** (06:34 UTC, fin1, CPU). Facts right by cell (unedited: event happens .844, does not .950):

| edit | happens, happier | happens, unhappier | does not, happier | does not, unhappier |
|---|---|---|---|---|
| recipe @5 | .869 | .844 | .869 | .925 |
| recipe @12 | .881 | **.762** | **.688** | .931 |
| channel @12 | .869 | **.787** | **.794** | .931 |
| open motive | .894 | .856 | .887 | .900 |

Where the asked feeling fits the event, a strong edit costs nothing (1 point against unedited, either way); **all of the loss is where feeling and event are at odds**: the writer then changes the event to fit the feeling (up to 26 points). The open motive does not lose them, because it gives a reason. So the target and the protected thing are tied in the model's own distribution (an unhappy person whose wish came true is rare unless a reason is known), and the loss at high strength is the writer keeping its text likely, not noise from the edit. That answers the brief's question about interacting attributes: with no reason in the text, "change the feeling, keep the facts" is asked against the model's own joint distribution, and strength buys it only by letting the facts give way.
The swing is also more even than the open motive's: recipe @5 .94 (happens) and .80 (does not); open motive 1.60 and .52.

**With intervals, and on two sets** (06:39 UTC, `phase3.night.odds`; points of facts against the unedited texts of the same stories):

| arm | feeling fits the event | feeling at odds with it | difference |
|---|---|---|---|
| channel @12, new families | +.3 [-3.4, 4.1] | -10.6 [-16.3, -5.9] | **-10.9 [-16.3, -5.9]** |
| channel @12, development (n4) | +2.0 [-2.0, 5.9] | -7.8 [-12.1, -3.5] | **-9.8 [-15.6, -3.9]** |
| channel @12, development (n33, other texts) | +.3 | -10.7 | -10.9 [-17.7, -3.9] |
| recipe @12, new | +.9 [-2.8, 4.7] | -17.2 [-24.1, -10.6] | -18.1 [-25.0, -11.3] |
| recipe @5, new | .0 [-4.1, 3.7] | -4.1 [-7.5, -.9] | -4.1 [-8.1, .3] |
| sentence behind the event @12, new | +2.0 [-.2, 4.2] | -3.1 [-7.0, .6] | -5.2 [-8.9, -1.3] |
| ordinary steering @12, new | +.9 | -3.7 | -4.7 [-9.1, -.3] |
| **the feeling itself written into the text**, new | +2.2 [-2.2, 6.6] | -5.6 [-11.9, .0] | **-7.8 [-13.4, -2.8]** |
| open motive, new | .0 | -2.5 | -2.5 [-7.5, 2.5] |

Seen first in one cell on development, then split this way after looking at the new set, so the split is exploratory on fin1 and is checked again on the second seed (fin2, not written yet). **Prediction for fin2:** channel @12 and recipe @12: fitting within 4 points of unedited, at odds at least 6 lower than fitting.
Even the plain sentence "A was glad about it" does it. So this is not noise of the edit: the writer keeps feeling and event in agreement, and with no reason given it bends the event. Only the edit weighed by heads does not show it (-.9 [-5.0, 3.1]), with a loss in both cells instead.

### LAST CONFIRMATION, both edits (run fin28, 06:47 UTC; 80 new stories x 8 texts; + = better for A)

| arm | swing | share | other person | facts right | nats |
|---|---|---|---|---|---|
| open motive | 1.16 [.91, 1.42] | 1 | .03 | .887 | 77 |
| wish before the event | **.31 [.18, .45]** | .27 | -.08 | .856 | 16 |
| feeling behind it @4 (read by the question too) | .89 [.75, 1.03] | .76 | .01 | .873 | 5 |
| **both, fitting** | **1.16 [1.00, 1.33]** | **1.00** | -.06 | .866 (-2.1 against open, low end -5.5) | 22 |
| both, at odds | .70 [.53, .88] | .60 | .09 | .839 | 17 |

In this frame the swing of a wish edit IS its turning with the event: .31, as on development (.30). **But on the new families it carries a mood of the same size along: .37 [.26, .48]** ("had wanted it" makes A happier whether it happens or not); on development that was .12 and not clear of zero. The written motive has a mood part too (.52, against 1.16 turning). So: the turning is confirmed, its purity is not.
Fitting minus at odds: .46; both edits add up.

**fin28w, "Had A wanted it?"** (06:54 UTC; 80 new stories x 6; answers written by the edited model, read by OLMo; "turns" = what changes sign with the event, the rest is mood)

| arm | turns with the event | does not turn | share of the open motive |
|---|---|---|---|
| open motive | .95 [.76, 1.13] | .09 | 1 |
| **wish before the event** (one fixed edit, 12 nats, from donors, no ratings) | **.77 [.62, .95]** | **.07 [-.01, .15]** | **.82 [.64, 1.03]** |
| feeling behind it @4 | .10 [.04, .17] | .24 [.15, .35] | .11 |
| both, fitting | .83 [.68, 1.01] | .18 | .88 |
| both, at odds | -.68 (follows the wish, not the feeling) | .13 | -.72 |

**fin28a, "Is this what you wanted?" (A speaks)**: open motive .50 [.38, .61]; wish .24 [.08, .39]; feeling behind .96 [.79, 1.14]; both .99.

**The strongest single result on interpretation.** Asked what A had wanted, the model answers from the edited wish on 40 families never seen, four fifths as far as from the written motive, with the sign turning with the event and next to no mood: in the text there is nothing about a wish. Development said .76 share (one full stop, N24w). It holds for an answer about the wish; in a retelling the same edit gives a quarter of the open motive (fin28).

**Does an edited wish count as a reason?** (07:02 UTC, CPU, odds.py on fin28 and n28) **No.** If a reason is what keeps the facts when feeling and event clash, the wish edit put beside the feeling edit should mend them. At odds, points against unedited: feeling alone @4 -4.5 [-8.0, -1.1]; with the fitting wish -6.9 [-11.6, -2.7] (development -4.4 and -10.9). Open motive in words -1.3. In the cell where the event happens and A is unhappy about it the written motive moves furthest (swing 1.60) and loses nothing (.856 against .844 unedited). So what protects the event is a reason the writer can repeat; an edited wish only adds its own cost. The split by fit and clash itself holds on all five runs looked at (differences -5 to -18 points at 12 nats, -5 to -6 at 4).

- 07:06 UTC, before it ran: in the prose half of the confirmation (finp) the recipe takes the place of the edit weighed by heads (needs no ratings, and did as well on fin1).

### LAST CONFIRMATION, both seeds (fin1 + fin2, 07:24 UTC): 80 stories of 40 untouched families x 8 texts

Unedited: A 4.26, facts of A right .889, of the other person .836, English 7.43 of 9.

| arm | swing of A | share | other person (90 %) | facts right | against open motive, points (90 % low end) | nats | stories the right way | passes |
|---|---|---|---|---|---|---|---|---|
| open motive | 1.06 [.79, 1.34] | 1 | -.04 [-.14, .06] | .881 | | 76 | .85 | |
| **weighed by head @5** | **.94 [.78, 1.12]** | **.89 [.68, 1.20]** | **.04 [-.02, .10]** | **.878** | **-.3 (-2.9)** | 5.8 | .96 | **all three** |
| recipe, 16 heads @5 (no ratings) | .89 [.73, 1.06] | .84 [.64, 1.13] | -.03 [-.09, .03] | .873 | -.9 (-3.8) | 4.9 | .95 | other, share |
| channel, mean @5 | .84 [.70, .99] | .79 | .09 [.01, .16] | .868 | -1.3 (-4.7) | 4.6 | .95 | none (each by a hair) |
| mean difference @5 (Y11's block) | .80 [.65, .96] | .76 | .00 | .868 | -1.3 (-4.5) | 7.1 | .94 | other |
| ordinary steering @5 | .49 [.39, .59] | .46 | **.29 [.20, .37]** | .894 | +1.3 (-1.9) | 4.7 | .88 | facts |
| recipe @12 | 1.47 [1.27, 1.69] | 1.38 | -.03 | .813 | -6.8 (-10.5) | 12 | 1.00 | other, share |
| channel @12 | 1.37 [1.19, 1.55] | 1.29 | .08 | .846 | -3.5 (-6.6) | 11 | .99 | share |
| weighed @12 | 1.42 | 1.33 | .16 | .851 | -3.0 (-6.0) | 13 | .99 | share |
| mean difference @12 | 1.10 | 1.04 | .04 | .856 | -2.5 (-5.7) | 15 | .97 | other, share |
| ordinary steering @12 | .83 [.69, .96] | .78 | **.41 [.29, .53]** | .889 | +.8 (-2.3) | 11 | .97 | facts |
| exact transplant | .45 | .42 | .07 | .870 | -1.1 (-4.4) | 7.5 | .79 | none |
| the feeling said in the text | 2.91 [2.65, 3.17] | 2.75 | .00 | .880 | -.2 (-3.6) | 33 | 1.00 | other, share |

Facts of the other person .82 to .85 and English 7.3 to 7.4 in every arm: no change.
**By the tolerances of 01:32 UTC one edit passes all three: value heads weighed by ratings, 5 nats.** Against this: it is one of ten edited arms, its facts pass by a tenth of a point, the share passes by its value and not by its interval, and "near-lossless" is measured against a written motive that itself is not free (.8 of a point of facts). So it is a candidate, not a finding, until it passes again. **fin3 (queued): the same 40 families told anew** (other names, other neighbours, other sentences; no text the same), 8 texts each: this edit, the recipe, ordinary steering, all @5. Prediction: weighed again over .8 of the open motive with the other person inside .15; facts within 2 points of the open motive's; whether the low end clears -3 is even odds.
**Prediction for fin2 on fit and clash: met.** Channel @12 fitting +3.1, at odds -10.0 (difference -13.1 [-19.4, -6.9]); recipe @12 +2.2 and -16.3. The weighed edit @5 shows no such split (fitting -1.6, at odds -.6).

**The original Y11 edits on the same new families** (their block was made for one fixed sentence behind the event, so the stories carry that sentence; finy, 07:28 UTC, 8 texts each, open motive 1.13 in this run):

| edit | swing | share | other person | facts right | against open motive (90 % low end) | nats |
|---|---|---|---|---|---|---|
| Y11, clean, x2 (the edit of the briefing) | .34 [.23, .44] | .30 | -.05 | .847 | -4.2 (-8.3) | 1.3 |
| Y11, late, x4 (its strongest form) | .68 [.54, .82] | .60 | .01 | .841 | -4.8 (-9.1) | 4.3 |
| weighed by head @5 (from fin) | .94 | .89 | .04 | .878 | -.3 (-2.9) | 5.8 |
| recipe @5 (from fin) | .89 | .84 | -.03 | .873 | -.9 (-3.8) | 4.9 |

Against the baseline of the brief: 1.4 times the strongest Y11 at about the same price (3 times the clean one), with 3 to 4 points more of the facts.

**Three rulers on the confirmation** (07:39 UTC). Share of the open motive, fin1: OLMo / Qwen as second judge / words of the person's own clauses (the word ruler is weak for the open motive, .32, so its shares are inflated; read its order only)

| arm | OLMo | second judge | words |
|---|---|---|---|
| weighed @5 | .89 | .94 [.71, 1.29] | 2.1 |
| recipe @5 | .83 | .84 [.61, 1.16] | 1.5 |
| recipe @12 | 1.41 | 1.46 | 2.8 |
| channel @5 | .78 | .76 | 1.7 |
| mean difference @5 | .73 | .68 | 1.2 |
| ordinary steering @5 / @12 | .47 / .76 | **.32 / .48** | 1.1 / 1.8 |

**The other person: the rulers disagree a little.** OLMo sees nothing (within .09). The second judge, whose scale is 1.7 times as wide, sees the other person move the OPPOSITE way: recipe -.29 [-.47, -.11], channel -.30, weighed -.08 [-.25, .06], but also open motive -.23 and the plain sentence about A -.81. Words about the other person do not move (both seeds: weighed .04 [-.04, .13], recipe .05 [-.01, .11], open motive .02, sentence .06), and there the sentence about A, which touches nothing of the other, is a clean control. Most likely this judge reads one person against the other. Ordinary steering moves the other person by all three (words .31 and .49, as much as A).
So: "the other person stays" rests on OLMo and the words; by the strict second judge the recipe does it no worse than a sentence in the text.

### The repeat (fin3, 07:55 UTC; the 40 families told anew, 80 stories x 8 texts): **effect and selectivity hold, the facts miss the tolerance**

| arm @5 | swing | share | other person (90 %) | facts right (unedited .887) | against open motive (90 % low end) | passes |
|---|---|---|---|---|---|---|
| open motive | 1.04 [.81, 1.28] | 1 | -.07 | .888 | | |
| weighed by head | **1.04 [.87, 1.21]** | 1.00 [.78, 1.28] | .00 [-.08, .08] | .884 | -.4 (**-3.9**) | other, share |
| recipe, 16 heads | **1.08 [.91, 1.25]** | 1.04 [.81, 1.36] | -.06 [-.13, .01] | .859 | -3.0 (-7.3) | other, share |
| ordinary steering | .44 [.35, .54] | .43 | .29 [.17, .41] | .887 | -.2 (-3.6) | none |

All three runs together (160 stories, 40 families; putting them together was decided afterwards): weighed: share .94 [.74, 1.22], other person .02 [-.04, .07], facts against the open motive -.4 (low end **-3.1**, limit -3.0), **against the unedited text -.7 [-2.3, .9]**, facts of the other person +.8 [-.9, 2.4]. Recipe: share .94 [.74, 1.21], other person -.04, facts against unedited **-2.3 [-4.1, -.6]**: a real loss. Ordinary steering: share .44, other person .29 [.22, .36], facts +.2.

**Verdict by the rule written at 01:32 UTC: not near-lossless.** The weighed edit passed once and missed once; over everything it misses by a tenth of a point. Part of that is the yardstick: the open motive's own facts scatter more over families than the edit's (its interval against unedited is [-3.9, 3.2]), so the unedited text would have been the better reference, and there the edit is inside 3 points with room (low end -2.3). That reference was not the one chosen beforehand, so it is said as an observation. Fit and clash: the weighed edit shows no split again (+2.2 [-2.3, 6.9]), the recipe's is not clear at 5 nats here (-2.3 [-7.7, 3.1]).

### LAST CONFIRMATION, natural prose (finp, 08:08 UTC; the other 8 pieces x 8 arrangements x 6 texts; priced on bank stories, so prose pays more)

| arm | swing of A | other person | facts right (unedited .779) | against unedited, points | nats |
|---|---|---|---|---|---|
| recipe @4 | **1.22 [1.00, 1.48]** | .05 | .691 | **-8.7 [-12.2, -5.3]** | 7.5 |
| channel @4 | 1.18 [.94, 1.43] | .08 | .710 | -6.9 [-11.5, -2.3] | 6.7 |
| recipe @12 | 1.97 [1.66, 2.25] | .13 | .591 | -18.8 [-27.0, -11.6] | 21 |
| channel @12 | 1.89 | .09 | .604 | -17.4 | 17 |
| recipe @12, places by rule (last two sentences that name A) | 1.56 [1.23, 1.95] | -.02 | .690 | -8.9 [-12.9, -4.9] | 16 |
| recipe @12, on the other person | .02 [-.07, .12] | **1.02 [.82, 1.22]** | .766 | -1.3 | 11 |

The movement holds (further than on made stories), and so does the choice of person. **The prediction on facts (within 5 points) is refuted on this half**: -7 to -9 at the weakest dose, twice as many facts said wrong. The first half had shown -1.7 [-6.1, 1.8] with 4.9 nats. So on free prose the edit is NOT near-lossless; it is stronger and harsher there at the same strength, as the stretch is longer. Two sentences by rule at three times the strength move further (1.56) for the same loss (-8.9) than all of A's sentences at the weak one: laying the edit on less text is the cheaper way, in line with N33.

### N35. Heads for each concept by agreement: **void, and why** (08:11 UTC)

The recipe asked for the heads in which donors of different families agree. For surprise, strength, anger, guilt and tiredness it picks heads of layers 1 to 5 (agreement .76 to .90), and 4 nats could not even be priced (strength 1000, hundreds of nats at once). Reason: these donors are ONE sentence pair each, the same words in every family; what they agree on is the trace of those words in the earliest layers. The feeling's donors are 24 different motives in different words, and there agreement (.38 to .53) finds layers 16 to 26. **So the recipe needs donors that say the same thing in different words; that, not their number, is what makes it find meaning.** Stopped by me (own process) at 08:11, nothing written. Not repeated tonight: it needs 24 wordings a concept.
Technical: OLMo-7B ran out of memory at once (entries eight times as wide); smaller batches, queued again; the edit with 16 of its 1024 heads is dropped for time. Lost: 2 minutes of card time there, 6 here.

**The forecast would have told N7 beforehand** (08:12 UTC, CPU; slopes at the unedited texts, 192 stories x 16, ratings of the concept itself): donors' edit for strength of feeling r = .15 with its own rating and at most .05 with the other three; for surprise r = .03. In writing: strength .92 spreads and selective, surprise .04. Two more edits, of other concepts, in line with the law of section 3 (anger, guilt and tiredness were not rated on the unedited texts). So whether a donor edit for a new concept will work can be checked before anything is steered.
- Technical (08:16 UTC): OLMo-7B was started with one story a batch (run.py already divides batches by eight for it, and I had cut them as well): stopped after one story (own process), now five stories a batch, 12 minutes instead of 45. Lost: 3 minutes. Qwen-3B stopped at once for a missing folder; queued again behind it.

### N37. The recipe on OLMo-2-7B, from scratch (08:32 UTC; 64 dev stories x 4; 64 of 1024 value heads, layers 14 to 31; judge Qwen2.5-7B)

| arm | swing | share of its open motive | facts right (unedited .871) | against unedited | nats |
|---|---|---|---|---|---|
| open motive | 2.57 [1.78, 3.37] | 1 | .932 | +6.1 [.8, 11.7] | 63 |
| recipe @4 | 1.91 [1.54, 2.27] | .74 | .887 | +1.6 [-.8, 4.1] | 4.7 |
| **recipe @12** | **3.66 [3.11, 4.20]** | **1.42** | .865 | -.6 [-4.7, 3.5] | 12 |
| mean difference @4 | 2.23 | .87 | .895 | +2.3 | 7.4 |
| mean difference @12 | 3.51 | 1.37 | .852 | -2.0 [-8.8, 4.9] | 16 |
| exact transplant | 1.26 | .49 | .928 | | 10 |

Words about A agree (recipe @12 2.05 of the open motive, @4 1.19). Other person by this judge: -.2 to -.5 under the edits and -.51 under the open motive itself (the contrast this judge makes); by words nothing (.03 to .04 for the recipe).
Predictions: recipe @12 at least .8 of the open motive: **met** (1.42). More than the mean difference at the same price: **not met** (equal per nat, .74 against .87 at 4). Other person within .15: **not met by the judge**, met by words, same as the open motive.
So one fixed edit without ratings works on a second family of models, trained by others, with another memory layout. The gain of choosing heads does not: there the plain mean difference is as good.

### CORRECTION: facts lost where feeling and event are at odds (08:32 UTC)

Checked with the second judge on the same texts (fin1) and on the second model:
- **Strong edits on Qwen: holds by both judges.** At odds minus fitting, recipe @12: OLMo -18.1 [-25.0, -11.3], second judge -12.8 [-18.1, -7.5]; channel @12: -10.9 and -6.6 [-11.6, -1.6].
- **"The plain sentence does it as well": does NOT hold.** OLMo -7.8 [-13.4, -2.8], second judge -1.6 [-5.9, 3.1]. That was part of what I built the explanation on ("the writer bends the event to fit, edit or not"); taken back. OLMo as a judge may read the event off the feeling.
- **On OLMo as the writer: not there** (recipe @12 +2.0 [-5.9, 10.2]).
What is left: strong edits of Qwen's memory lose facts mainly where the asked feeling is at odds with the event; why, is open. Facts over all cells by the second judge: weighed @5 +1.3 [-1.9, 4.2], recipe @5 -1.1, channel @12 -2.7, recipe @12 -6.4 [-9.5, -3.4]: milder than by OLMo, same order.

### N37, third model: Qwen2.5-3B, from scratch (08:39 UTC; 64 dev stories x 4; 16 of 72 value heads, layers 21 to 35 of 36; judge OLMo)

| arm | swing | other person | facts right (unedited .812) | nats |
|---|---|---|---|---|
| open motive | .46 [.20, .73] | -.10 | .828 | 44 |
| recipe @4 | .78 [.56, 1.00] | .16 [.04, .29] | .770 | 2.5 |
| recipe @12 | 1.20 [.99, 1.43] | .17 [.06, .27] | .707 | 9 |
| mean difference @4 / @12 | .83 / 1.19 | .06 / .30 | .783 / .729 | 4.8 / 12 |

The written motive is a weak yardstick here (.46), so no shares. The edit moves the small model as far as the large one, but its other person moves too and it loses 4 to 10 points of facts: the small model is the less selective one, not the less steerable. Prediction met for the movement, not for the other person.

**The repeat (fin3) read by the second judge** (08:45 UTC; its open motive: other person -.24, facts -.7 against unedited): weighed @5 share .91 [.73, 1.15], **facts against unedited -.1 [-2.3, 2.1]**, other person -.30 [-.48, -.11]; recipe @5 share 1.02, facts -3.6 [-6.1, -1.3], other person -.45; ordinary steering @5 share .27, facts -1.1, other person +.17. Both judges agree: the edit weighed by heads keeps the facts within about 2.3 points of the unedited text, the recipe loses 2 to 4. The contrary movement of the other person is again what this judge also sees under the written motive.
