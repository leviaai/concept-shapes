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
