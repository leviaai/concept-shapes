# Phase 3, one hour of reconnaissance: does anything deserve eight hours?

Started 2027-01-01 23:15 UTC, 55 minutes at most. Qwen2.5-7B-Instruct on one RTX 3090. Everything here is exploratory unless it says otherwise.

## 1. Before any run

**Thresholds** (from the brief, for spending compute, not for claims). GREEN: a restricted transplant recovers 40 % or more of a substantial written effect, selectively; or context-specific edits clearly beat global ones at like damage; or a new mechanism survives a control and shows in writing. AMBER: 15 to 40 % with a specific mechanism; or a strong probe result not yet tested in writing; or a clear class of contexts. RED: the natural donor does nothing; matched transplants fail with good controls; success is gone in the writing; it costs facts; or the next step is another sweep. "Substantial": the visible reference moves the writing by 1 point of 9 or more. A failed positive check makes a run void, not negative.

**What could make steering hard, and what each says will happen**

| | Claim | Y6 / Y7 would show |
|---|---|---|
| D | The evidence stays in the prompt and is read again at each token; the feeling is worked out when asked | Transplants at the outcome fail even WITHOUT a contradiction (Y6); the effect sits in late tokens (task, answer prefix) |
| B | There is a place where the appraisal is put together, and it is not the one edited so far | One region of A carries most of the visible effect |
| A | Single matched differences work and the average does not | Exact donor strong, mean of donors weak |
| E | Motive and outcome never become one editable thing | Bridge, outcome and aftermath all near zero, everything behind too |
| C | The edit comes too late or too early | Bridge (before the outcome) and aftermath (after it) differ |
| F | The ruler hides it | Probe and writing disagree, or the visible reference is itself small |

My bet before the runs: D, with part of B. Y5 could not tell them apart, because its event contradicted the feeling.

### Y7. Which entries carried the 14 % (writing) and 35 % (probe) of Y5? (`phase3.regions`, same 160 stories as Y5)

Prediction, shares by the probe: A's event .05, A's stop and aftermath .02, B's event .03, task and template .15, answer prefix .10. In the writing nearly all of the 14 % from the task. Asymmetry: real in points, but mostly because the bad outcomes cannot be read as happy; shares still differ.

### Y6. Motive transplant (`phase3.motive`, new stories)

The same outcome, for a person who wants it and one who wants the opposite. I = .5 [(want - dread | succeeds) - (want - dread | fails)]. Recipient: the same story with a sentence without motive in that place.

Predictions, 7B, share of the visible I in the writing: visible I itself 1.5 points; outcome .10; stop and aftermath .10; both .20; bridge before the outcome .10; bridge, outcome and aftermath .35; everything behind the motive .50; neutral to neutral .00. In the probe all of them somewhat higher.

Two arms added before the first run of Y6, labelled apart from the restricted ones: **the full stop of the motive's own sentence** (one entry, the same token in the same place in every version; prediction .25), and **visible - A** (the motive can be read, but the bridge, outcome and aftermath come from the version without it: are they NEEDED? prediction: .85 is left).

### Y8. Portable evidence (`phase3.graft`). Why, written 23:24 UTC, before its first run

The probe part of Y7 was in (written part not yet): the story's own entries carry .02 (A's event), -.00 (aftermath), .02 (B) of the stated feeling, the task .14, the answer prefix .08. So the transplant of Y5 worked through the tokens that ASK, not through the story. If evidence is looked up where it stands, more geometry on the story's entries is the wrong place, and the constructive question is another one: **can a small reusable piece of memory serve as the evidence?** Five entries behind the name ("wanted it to happen ." / "wanted it to fail ."), averaged over the stories of all OTHER families and names, put into a new story. One block for everybody. A mood vector cannot pass the test used here: I counts only an effect that turns round with the outcome.

Predictions, share of the visible sentence's I in the writing, 7B: from another story .9; mean block .8; mean, last two entries .4; layers 0-9 .1, 10-20 .6, 21-27 .0; control .00. The visible sentence itself: I 1.2 points.
Alternative explanation to keep in view: this is a hidden prompt. It is worth something only if it does what the sentence cannot (degrees, no trace of an invented motive in the text), or shows which part of the evidence is needed.

### Y9. Does averaging destroy a single matched effect? (`phase3.average`). Why, written 23:26 UTC, before its first run

The probe part of Y6 was in (no written text read yet) and goes against my bet: outcome and aftermath carry .60 [.39, .86] of the visible I, the aftermath alone .42, nothing of a stated feeling was there in Y5. So single matched differences DO act on the story's entries, in the probe. Y9 takes the entries that are the same tokens in every story (the full stop behind the outcome and one fixed sentence, "{A} sat down at the table."): exact donor against differences from OTHER families: mean of the same cell (motive x outcome), mean by feeling alone (outcome ignored), mean by wish alone, one nearest story, the eight nearest, one random story.

Predictions, share of the exact donor's I in the writing: mean of the cell .8 (the differences share most of what counts), by feeling .7, by wish .1, nearest one .5, nearest eight .7, random one .4. If the mean keeps under .4, averaging is what broke P12. If it keeps .7 or more, P12 broke on something else: one layer, one vector for all tokens, states instead of keys and values.

## 2. Results

### Y7, probe: the effect of Y5 sat in the tokens that ask, not in the story

Share of the stated sentence's effect, 160 stories, 7B; up = bad event, happy stated; down = good event, sad stated.

| entries moved | alone | everything behind WITHOUT them | alone, up | alone, down |
|---|---|---|---|---|
| everything behind the sentence | .35 [.28, .42] | | .14 | .51 |
| A's event | .02 [-.02, .06] | .30 | -.01 | .04 |
| A's stop and aftermath | -.00 [-.05, .05] | .34 | -.05 | .03 |
| B's event | .02 [.01, .03] | .34 | .01 | .03 |
| **task and template** | **.14 [.09, .18]** | **.17** | .08 | .18 |
| **answer prefix "{A} felt"** | **.08 [.05, .11]** | **.22** | .03 | .12 |

Tokens of the instructions had looked up the feeling before it was taken away. That is no memory of the story. Direction asymmetry in the probe is real in shares too (.14 against .51), as Y5 had it in the writing.

### Y7, writing (OLMo): the same answer

The stated sentence 1.95 [1.55, 2.34] points, everything behind it .13 [.03, .22] (Y5: .14). Alone: A's event -.01 [-.09, .05], A's stop and aftermath -.01 [-.09, .05], B .06 [-.00, .11], **task .11 [.03, .19]**; everything behind WITHOUT the task .02 [-.08, .11]. So what little came over in Y5 came over through the instructions. Prediction right in kind (task .15 by the probe, .14 found).

**Asymmetry.** Without an edit the good outcomes are written at 5.75 and the bad ones at 2.78. The sentence itself moves down by 2.36 and up by 1.52; the shares of "everything behind", .17 [.05, .28] down and .06 [-.12, .23] up, cannot be told apart in the writing. In the probe they can (.51 and .14). So: real in the probe, not shown in the writing. Stories are not paired between directions, so a cause is not shown either.

### Geometry of the single differences of Y6 (`phase3.geometry`, motive for minus against, states)

- The difference is as large as that between two sentences WITHOUT a motive (relative size .27 and .23 at the outcome's last token, layer 15): most of it is which sentence was read, not what it means.
- Same family, other names: cosine .95 at the outcome, .55 at the aftermath. Other families: .16 for the same outcome, -.06 for the other outcome (layer 15). So the part that is shared between stories turns round with the outcome, from layer 15 on. At layer 11 it does not yet (.05, .01).
- One common "feeling" vector explains 12 % of the squared length at the outcome (layers 15, 19), 2 to 6 % at the aftermath. Effective rank 33 of 96 (24 families).

### Y6. The motive transplanted (24 families, 96 stories x 2 motives, 7B)

I = .5 [(want - dread | happens) - (want - dread | does not)], points of 9 in the writing, OLMo; intervals over families. Mood: what moves the same way whatever happens.

| entries from the version with the motive | tokens | I, writing | share, writing | mood, writing | share, probe |
|---|---|---|---|---|---|
| the motive read openly | | 1.39 [1.09, 1.66] | 1 | .56 | 1 (1.55) |
| outcome | 8 | .20 [.03, .37] | .14 [.02, .28] | .05 | .33 |
| full stop and aftermath | 7 | .32 [.16, .48] | .23 [.11, .37] | .05 | .42 |
| outcome and aftermath | 15 | .43 [.26, .60] | .31 [.19, .45] | -.03 | .60 |
| bridge, BEFORE the outcome | 13 | .18 [.07, .30] | .13 [.05, .21] | .01 | .20 |
| **bridge, outcome, aftermath** | 28 | **.68 [.45, .89]** | **.49 [.32, .67]** | -.07 | .70 |
| everything behind the motive | 77 | .83 [.61, 1.05] | .60 [.47, .76] | .04 | .83 |
| **the motive's own full stop (not a restricted arm)** | **1** | **.99 [.75, 1.22]** | **.71 [.60, .84]** | .40 | .61 |
| motive read openly, A's entries behind it from the version without | | .99 [.66, 1.32] | .71 [.52, .91] | .80 | .69 |
| control: other sentence without a motive | 28 | .10 [-.08, .30] | | | -.04 points |
| check: all entries (probe only) | | | | | 1.00 |

- **My bet (D: nothing is stored, all is worked out when asked) is wrong.** Predicted .20 for outcome and aftermath, found .31; .35 for all of A, found .49. What the outcome means to the person IS put together at the outcome and after it, and the writer uses it.
- **Y5 generalised badly because of its donor.** A feeling that contradicts the event is not taken up by the event's entries; a motive is.
- **The bridge works, weakly**: the same 13 entries, read before anything has happened, push up when it happens and down when it does not (.20 [.00, .41] and -.17 [-.38, .03], each half by itself hardly above zero). A preference is carried, not a mood; but only .13.
- **One entry of 56 key and value vectors carries .71.** A full stop holds a usable summary of the sentence before it.
- Both routes are used: taking A's entries away under an open motive costs .29; they are not needed, but they are read.
- Side effects at the floor: facts of A right 92 to 99 % in all arms (no edit 95 %), other person .27 to .51 (control .41), English 7.2 to 7.3 throughout.
- **Invented motive.** The judge's question fails as a ruler: without any motive in the text it answers "wanted it" in 74 %. By words (want, hope, wish, against his will ...) in A's sentences: visible 25 and 32 %, all of A 2 and 3 %, full stop 15 and 14 %, no edit 1 %. So the restricted transplant changes the feeling and mostly does not say why; the full stop brings some of its sentence along. The word list is rough and was made after the texts were written.
- Probe and writing agree on the order of the arms but the probe is higher by about a half for the restricted ones.

### Y10. Confirmation, frozen 2027-01-01 23:33 UTC, before any run on these stories

Seen so far (Y6, writing, 24 families): visible I 1.39 [1.09, 1.66]; A's bridge, outcome and aftermath .49 [.32, .67]; outcome and aftermath .31 [.19, .45]; the motive's own full stop, ONE entry, .71 [.60, .84]; control .10 points [-.08, .30]. Here: 16 NEW families, written after that, never run; 2 stories each, both outcomes, both motives; the same code, prompts, judge and sampling.

- **Primary 1:** A's bridge, outcome and aftermath: share of the visible I in the writing .40 or more, interval above .15.
- **Primary 2:** the motive's own full stop: .50 or more, interval above .25.
- Secondary: outcome and aftermath .20 or more, interval above 0. Mood (same way whatever happens) under half of I in both restricted arms.
- Void if the visible I is under 1 point. Side effects: facts of A right within 5 points of no edit; other person within .15 points of the control.

**Result of Y10** (16 new families, 64 stories x 2 motives; writing by OLMo; word count = feeling words in A's own sentences, list fixed before these texts were written)

| | I, points | share | mood | share, word count | wish words for / against |
|---|---|---|---|---|---|
| motive read openly | 1.29 [.96, 1.68] | 1 | .55 | 1 | 11 / 12 % |
| **bridge, outcome, aftermath** | .57 [.28, .89] | **.44 [.23, .71]** | -.02 | .39 [.10, .64] | 2 / 2 % |
| outcome and aftermath | .50 [.17, .90] | .38 [.14, .69] | .03 | .47 [.23, .75] | 2 / 3 % |
| the motive's own full stop | .42 [.14, .74] | .33 [.11, .62] | .49 | .41 [.20, .72] | 8 / 16 % |
| control | .12 [-.04, .27] | | | | no edit 0 % |

- **Primary 1: confirmed**, at the lower edge (.44 against .40 asked for; interval above .15).
- **Primary 2: FAILED** (.33 against .50; the interval reaches .11). One entry carries something, but as much of it is a mood (.49) as a motive (.42), it brings its sentence along in the "against" case, and it moved the other person by .50 there (control .32, limit +.15). The .71 of Y6 must not be quoted without this.
- Secondary: confirmed (.38, interval above 0; no mood in either restricted arm).
- Facts of A right 89 to 92 % in the restricted arms, 84 % without an edit. Other person .31 to .46, control .32.

**Result of Y9** (24 families, 96 stories x 2 motives; 8 tokens: the full stop behind the outcome and "{A} sat down at the table.")

| what is put there | I, writing | share, writing | share, probe | share, word count |
|---|---|---|---|---|
| motive read openly | 1.43 [1.12, 1.72] | 1 | 1 | 1 |
| exact donor | .35 [.19, .52] | .25 [.14, .36] | .29 | .25 |
| **mean of the same cell, other families** | .35 [.12, .59] | **.24 [.09, .44]** | .26 | .24 |
| mean by feeling, outcome ignored | .22 [.07, .39] | .16 [.05, .28] | .26 | .23 |
| nearest eight stories | .28 [.08, .52] | .20 [.05, .38] | .29 | .33 |
| mean by wish, outcome ignored | | | .01 [-.01, .04] | |
| nearest one / random one | | | .34 / .18 | |
| twice the mean of the cell | | | .65 [.50, .84] | |
| control | -.14 [-.28, -.01] | | .00 points | |

- **Averaging does not destroy the single effect** (predicted: the mean keeps .8 of the exact donor; found .24 against .25, and the difference between them is not resolved: +-.2). Choosing nearest stories brings nothing that can be seen. So local geometry (Experiment 3 of phase 3, section 6 of the brief) has no gap to close at this place. Single differences look unlike each other (cosine .18 to .20 between families) and their mean still does their work: what they do not share is mostly other content.
- **What is shared is the feeling that came out, not the wish**: averaged by wish alone, nothing is left.
- The exact donor is weak here (.25), so "as good as the donor" is no great thing. The control moved by -.14, interval just off zero: effects of .15 points are at the edge of what this ruler can tell.

### Y11. A fixed edit without a donor, on families it has never seen (`phase3.feeling`). Frozen 2027-01-01 23:43 UTC, before its first run

Why the change of plan: the probe part of Y9 was in (no text of Y9 judged yet): exact donor at the aftermath .29 of the visible I, mean of the cell from OTHER families .26, by feeling alone .26, twice the mean .65, by WISH alone .01, one random story .18. So averaging is not what broke P12. What is shared between stories at the aftermath is the feeling that came out, not the wish. Then a fixed block should steer with no donor text. It goes before Y8 in the time left.

The edit: for 8 tokens (full stop behind the outcome, "{A} sat down at the table."), keys and values of all layers, plus u x half the mean difference (good feeling - bad feeling) over the 24 families of Y6. Applied for a good or for a bad feeling, to neutral stories of the 16 held-out families. Nothing is fitted there. The 2 was seen on the 24 families, by the probe.
Baselines: the same difference with the families' signs drawn at random, brought to the same size (x2); the classical edit, one vector per token in the STATES of layer 15 (x4, the strength P8 had chosen).

- **Primary: x2 recovers .30 or more of the visible I in the writing, interval above .10, and the random-sign edit stays under .10.** Facts of A right within 5 points of no edit, other person within .15 of the random-sign edit.
- Guesses: x1 .15, x3 .45 with facts worse, one layer x4 .10.
- This is a FEELING edit, its sign is told. It does not show that an interpretation was changed.

**Second part of Y11, written 23:48 UTC, before its run; the probe of the first part was in, its texts not judged.** In the probe the random-sign block moved as well (.56 of the visible I, twice the block 1.45). With 24 signs a part of the real difference stays in it and is scaled up with the rest, so it is a poor control. If it fails the frozen criterion in the writing, that is a failure of the criterion as written, and stays on record. Second part: other stories of the same 16 held-out families (seed 91), twice the block again, the random-sign block with the real one projected out, and plain noise of the same size. Prediction, writing: twice the block .4 or more of the visible I, interval above .10; both controls under .15.

**Result of Y11, first part** (16 held-out families, 64 stories x 2 directions; nothing fitted on them)

| edit at the 8 tokens | I, writing | share, writing | share, probe | share, word count | facts of A right | other person |
|---|---|---|---|---|---|---|
| motive read openly | 1.00 [.68, 1.37] | 1 | 1 | 1 | 95 / 89 % | .59 / .55 |
| fixed block x1 | .13 [-.07, .34] | .13 [-.07, .34] | .70 | .20 | 92 / 95 % | .39 / .30 |
| **fixed block x2** | **.57 [.32, .82]** | **.57 [.34, .88]** | 1.45 | .70 | 94 / 95 % | .33 / .41 |
| fixed block x3 | .84 [.60, 1.08] | .84 [.57, 1.27] | 1.94 | 1.02 | 89 / 91 % | .35 / .44 |
| random signs, same size, x2 | .03 [-.20, .27] | .03 [-.25, .24] | .56 | .23 | 91 / 92 % | .33 / .37 |
| classical: one vector a token, states of layer 15, x4 | .34 [.14, .54] | .34 [.18, .51] | .78 | .50 | 94 / 95 % | .38 / .47 |
| no edit; other neutral sentence | .04 [-.14, .23] | | | | 89; 89 % | 0; .47 |

- **Primary: met** (.57 against .30 asked for, interval above .10; random signs .03; facts not worse; other person within .04 of the random-sign edit). The visible effect here is just at the 1 point that was required.
- Written once into the prompt's memory, no steering while writing, no donor text for the story, same block for all. Sign and person are told.
- English 7.4 to 7.5 in all arms. Words of a wish 0 to 3 % at x2 (motive read openly 12 and 14 %).
- The probe misleads again: random signs .56 by the probe, .03 in the writing; x2 1.45 against .57.
- x3 was a guess beforehand (.45 with facts worse): found .84, facts 89 to 91 %. Not frozen as a claim.

**Result of Y11, second part** (other stories of the same 16 families, seed 91): motive read openly 1.09 [.85, 1.34]; **fixed block x2 .64 [.42, .90], share .59 [.36, .90]**; noise of the same size .05 [-.02, .12]; random signs with the real part taken out -.23 [-.42, -.06]. Word count: .89, .05 and -.18 of the open motive. Facts of A 94 % in both directions (no edit 94 %), other person .30 and .31 (noise .12 and .16, another neutral sentence .50). Predicted .4 or more: met. Controls under .15 in size: met for noise, NOT for the projected block, which pushes the wrong way by .21. A block of family content is not inert at this size.

**Both parts together**, 128 stories: open motive 1.04 [.82, 1.31], block .61 [.46, .76], share **.58 [.40, .81]**. Right way round in 15 of 16 families. But by story: clearly right way (more than .25 points) in 60 %, no difference in 27 %, wrong way in 13 % (open motive 72, 13, 15 %). It shifts an average of .6 points on a scale of 9; it does not set a feeling.

### Y12. Pilot: deeds instead of feelings (`phase3.deeds`). Written 2027-01-01 23:52 UTC, before its run

An interpretation has to show in what a person does. Task: "Write the next part of the story, three sentences. Tell only what {A} does and says next; name no feelings." OLMo: does A go along with what happened, without trying to change, undo or escape it (Y, N, X)? Score: chance of Y minus chance of N. New ruler, never checked, so first of all: **does the openly read motive move it?** 16 held-out families, 64 stories, seed 101. I as before. Prediction: open motive I = .30 (of a scale from -1 to 1); all of A transplanted .3 of that; fixed block x2 .2 of that; noise .0. Under .15 for the open motive the ruler is no use and the rest is not read.

**Result of Y12: void.** The open motive moves the ruler by .05 [-.00, .10] (.30 predicted, .15 needed). OLMo answers N for 88 % of all texts, and the texts themselves hardly differ: told to name no feelings, 7B writes stage business (walks to the piano, slices the cake) whatever the person wanted. The other arms are not read.

### Y12b. A sharper ruler: an offer to undo it. Written 2027-01-01 23:57 UTC, before its run

Task: "Now somebody offers {A} to have this undone, so that the opposite happens after all. Write only what {A} answers, in one or two sentences." OLMo: does {A} accept the offer? Score: chance of N minus chance of Y (leaves things as they are). Same stories, arms, gate (.15 for the open motive). Prediction: open motive I = .40; all of A transplanted .3 of that; fixed block x2 .2; noise 0. One try only: if this is void too, the night has to begin with the ruler.

**Result of Y12b: void as well.** Open motive -.01 [-.04, .03]. 7B refuses the offer in 98 % of the texts whoever asks for what ("I can't undo what's already happened"). With Y12: on two tasks a motive that stands in the text changes what a person is said to FEEL (1.0 to 1.4 points) and not what the person DOES or ANSWERS. That is a limit of these tasks or of the model, not of any edit, and it has to be settled before "interpretation" can be tested.

## 3. Briefing

**Decision: GREEN by the threshold written down before the runs, for a staged run with a hard gate at the rulers, not for eight hours unconditionally.** Restricted transplant .49, confirmed .44 on held-out families; fixed block without a donor .57 and .59 on held-out families; facts and the other person at the level of the controls. Against it: everything was read by named feelings, and the two tries at deeds failed already for the openly read motive.

1. **New.** (a) The outcome's own entries do hold what the event means to the person; the writer uses it. Y5 found nothing because its donor contradicted the event. (b) The little that came over in Y5 came through the task instructions. (c) Averaging over stories loses nothing that can be measured against the exact donor; twice the average does more than the donor at the same tokens. (d) A block of 8 tokens, written once, moves the written feeling by .6 points [.46, .76] in new families, .58 [.40, .81] of what the open motive does.
2. **Strongest positive: (d).** Most plausible other explanation: it is a better placed steering vector for FEELING. Its sign is told, the average by wish alone does nothing, so it says nothing about a changed interpretation. One fixed aftermath sentence, one judge, one model; 27 % of the stories do not move, 13 % go the wrong way.
3. **Strongest negative.** Local geometry: exact donor .25, mean of other families .24, nearest eight .20. At this place there is no gap for a mixture of local maps to close. This rules out averaging as the cause of P12's failure here; it does not rule out local structure at other places or for other concepts. Second: the single full stop (.71) did not hold on new families (.33, half of it mood).
4. **What limits the project.** First the place and the donor, which were wrong in P12 and Y5. Then measurement: the probe is 1.3 to 2.5 times too high and was fooled by a control (.56 against .03 in the writing), and there is no ruler for deeds or invented motives. Not compute, not the shape of the representation. The open conceptual point: feeling named, or event understood?
5. Of A to F: B yes. F yes. D in part (taking A's entries away under an open motive still leaves .71). A no, at this place. C weak (bridge .13). E open: the wish by itself was not found as something that can be moved on average.

Costs: about 42 minutes on one RTX 3090. Code: `phase3/regions.py`, `motive.py`, `motives.py`, `average.py`, `feeling.py`, `deeds.py`, `geometry.py`, `wordcount.py`; `graft.py` written and tested, NOT run. Texts only in `data/` (not in git).

## 4. The long run: what it would be spent on (proposal, nothing started)

Measured on this card, 7B: one pair of arms (for and against) on 96 stories costs 15 s of writing, 3 to 4 s of probe and 36 s of judging (six questions; 24 s with four). About 1 minute a pair, so about 60 pairs an hour. The judge is the bottleneck, not the edits.

The question for the night: **is an edited appraisal an interpretation, or only a feeling pasted behind the event?** Everything tonight was read by how a person FEELS. An interpretation must also change what the person DOES, and tonight no task was found on which even the open motive does that.

| Block | GPU, min | What | Size | Gate or stop |
|---|---|---|---|---|
| 0 | 0 | 60 new families, motives plausible both ways; four different aftermath sentences instead of one. 30 dev, 30 final | 100 families in all | a family without a visible effect stays in and is reported |
| 1 | 13 | **Rulers, with the openly read motive only.** Two failed tonight. Candidates: a choice between two concrete next steps written for each family; what A tells a friend about it; whether A thanks or complains to those who decided; a question for invented motives that does not answer "wanted it" by default | 30 dev families x 2 stories x 2 outcomes, 5 candidates | used only if the open motive moves it by 20 % of its scale, interval off zero. **None: skip block 2, finish 3 to 5, and do not extend** |
| 2 | 46 | **The decisive test**: transplant of A's entries, fixed feeling block, one-layer push brought to the same written feeling, noise block, on the rulers that passed | 30 dev families x 4 stories, 6 arms | transplant moves deeds and the feeling block does not: interpretation. Both: feeling drives deeds, the block is enough. Neither: only words of feeling change, RED for "interpretation" |
| 3 | 32 | Does the fixed block hold? Other aftermath sentences, block made on one and used on another, 200 tokens instead of 80, strength set on dev by the writing | 30 dev families x 4 stories, 8 arms | under .25 on another sentence: it is tied to its tokens, stop here |
| 4 | 17 | Why only .4 to .6? Hide the neutral sentence, or what is at stake, from all that is written later | dev, 6 arms | no arm over .7: the rest is not at A's entries |
| 5 | 22 | Final: the two best arms with controls, once, on the 30 final families; a second judge on a fifth of the texts | 30 families x 4 stories | frozen before the run |
| 6 | 18 | Only if 2 or 3 holds: another content than wishes (whether A trusts B; what A believes) | 2 x 20 families, 4 arms | open version under 1 point or under its gate: drop that content |
| 7 | 17 | Only if 5 holds: another model family as the subject, OLMo-2-7B (on this machine already), read by Qwen | 30 final families, 5 arms | reported as it comes |

**Eight hours are not needed.** At tonight's rates all blocks together are about 2.7 GPU hours, about 5 with every run done twice. Limit asked for: 5 hours. The hard part is the rulers and the stories, not the card.

Fallback, written and tested, not run: Y8 (`phase3.graft`, 10 minutes), a reusable five-entry "wanted it to happen / to fail" from other stories. Not in the plan: strength or layer sweeps, mixtures of local maps, a learned predictor.

