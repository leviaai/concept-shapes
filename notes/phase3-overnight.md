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
