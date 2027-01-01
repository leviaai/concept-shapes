"""Do the mixtures of causal/levers.py change what the model writes, or only how it answers the questions they were made from? (N16)
    python -m causal.written write MODEL    32 test letters a trait (label 0), said again in the model's own words while the edit acts on the letter -> data/causal/<model>/written.json
    python -m causal.written write MODEL 2,4      the same edits two and four times as strong, for MORE and the three traits that the retellings pass on and that some edit moved -> written_more.json
    python -m causal.written judge MODEL [more]   OLMo-2-7B (behave/olmo.py; the card) reads every text for all five traits, facts kept and English, without knowing the edit -> results/causal/<model>/written.json

  moved   shift of the trait, in gaps: 1 = the distance between unedited retellings of letters with label 1 and with label 0      leak, worst   mean and largest |shift| of the other four, points of 9
  kept, english   shift against the unedited retelling, points of 9        judge_on_letters   how well this judge tells the two kinds of ORIGINAL letters apart (AUC, .5 = chance): where it is low, believe nothing
  A trait whose two kinds of letters are less than SEEN points apart in the unedited retellings cannot be tested: the model does not pass it on. Its `moved` is null and it is left out of the means
  random  a push of the length and at the layer of the plain vector: what any push of that size does
Intervals: letters drawn again, 4000 times. The edits and their strengths are those of levers.py, chosen on validation letters by the model's own answers; nothing is chosen here"""
import json, os, sys
import numpy as np
from shapes.protect import F, READ
from shapes.record import HERE

EACH = 32; KINDS = ("mean", "split", "ask", "mixture of vectors, Fisher", "mixture of all, Fisher", "mixture of all, Fisher, letter by letter", "mixture of all but the questions, Fisher"); MORE = ("mean", "split", "mixture of vectors, Fisher", "mixture of all, Fisher, letter by letter", "mixture of all but the questions, Fisher"); TRAITS = ("tone", "hurry", "style"); SEEN = .25
short = lambda m: m.split("/")[-1]; path = lambda m, k, more=None: f"{HERE}/{k}/causal/{short(m)}/written{'_more' if more else ''}.json"


def write(model, more=None):
    import torch
    from shapes.protect import Letters
    from shapes.steer import Lab
    lab = Lab(model); B = Letters(lab); P = torch.load(f"{HERE}/data/causal/levers_{short(model)}.pt"); T = B.sets["test"]; O = dict(all=dict(ids=T, none=B.retell(T))); g = torch.Generator().manual_seed(0)
    for t, f in enumerate(F):
        if more and f not in TRAITS: continue
        I = [T[i] for i in np.random.default_rng(t).permutation(len(T)) if B.y[T[i], t] == 0][:EACH]; none = dict(zip(T, O["all"]["none"])); O[f] = dict(ids=I, none=[none[i] for i in I], edits={})
        E = {k: P[f][k]["push"] for k in KINDS if k in P[f]}; l, d = max(P[f]["mean"]["push"].items(), key=lambda v: v[1].norm()); z = torch.randn(d.shape, generator=g); E["random"] = {l: z / z.norm() * d.norm()}
        if more: E = {f"{k}, x{x}": {l: float(x) * d for l, d in P[f][k]["push"].items()} for k in MORE for x in more.split(",")}
        for k, push in E.items(): L = tuple(push); O[f]["edits"][k] = B.retell(I, L, tuple((lambda h, d=push[l].cuda(): h + d) for l in L))
        print(f, {k: v[0][:60] for k, v in O[f]["edits"].items()}, flush=True)
    os.makedirs(os.path.dirname(path(model, "data")), exist_ok=True); json.dump(O, open(path(model, "data", more), "w"), ensure_ascii=False)


def score(D, t, gap, B=4000):
    """D [letters, five traits]: rating with the edit minus without, NaN = not readable"""
    o = [j for j in range(5) if j != t]; f = lambda x: (lambda m: (m[t] / gap, np.abs(m[o]).mean(), np.abs(m[o]).max()))(np.nanmean(x, 0)); g = np.random.default_rng(0); Z = np.array([f(D[g.integers(0, len(D), len(D))]) for _ in range(B)]); lo, hi = np.quantile(Z, (.025, .975), axis=0); v = f(D)
    return dict(n=len(D), shift=dict(zip(F, np.nanmean(D, 0).round(3).tolist())), **{k: dict(mean=float(v[i]), lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(("moved", "leak", "worst"))})


def auc(x, y): a, b = x[y == 1], x[y == 0]; return float(((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean()))


def means(E, ok): K = [k for k in E[ok[0]] if all(k in E[f] for f in ok)]; return {k: {**{q: float(np.mean([E[f][k][q]["mean"] for f in ok])) for q in ("moved", "leak", "worst")}, **{q: float(np.mean([E[f][k][q] for f in ok])) for q in ("kept", "english")}} for k in K}


def judge(model, more=None):
    from behave.olmo import ASK, Judge
    O = json.load(open(path(model, "data", more))); G = [f for f in F if f in O]; D = [json.loads(l) for l in open(f"{HERE}/texts/messages.jsonl")]; Y = np.array([[d[f] for f in F] for d in D], float); ids = O["all"]["ids"]; J = Judge(); Q = {}
    trait = lambda t: [f'A message:\n"{t}"\n\n{READ[f]}\nAnswer with one digit from 0 to 9.' for f in F]; whole = lambda t, i: [*trait(t), ASK["kept"].format(t=t, s=D[i]["text"]), ASK["english"].format(t=t)]
    jobs = [[trait(D[i]["text"]) for i in ids], [trait(t) for t in O["all"]["none"]]] + [[whole(t, i) for t, i in zip(T, O[f]["ids"])] for f in G for T in (O[f]["none"], *O[f]["edits"].values())]; [Q.setdefault(q, len(Q)) for j in jobs for r in j for q in r]
    P = J.read(list(Q)); m = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); rate = lambda j: np.array([[m[Q[q]] for q in r] for r in j]); V = [rate(j) for j in jobs]; y = Y[ids]
    gap = [float(V[1][y[:, j] == 1, j].mean() - V[1][y[:, j] == 0, j].mean()) for j in range(5)]; R = dict(model=model, judge="OLMo-2-7B, mean digit", split="test letters of texts/messages.jsonl", judge_on_letters={f: auc(V[0][:, j], y[:, j]) for j, f in enumerate(F)}, judge_on_retellings={f: auc(V[1][:, j], y[:, j]) for j, f in enumerate(F)}, gaps=dict(zip(F, gap)), edits={}); ok = [f for f, g in zip(F, gap) if g >= SEEN and f in G]; [print(k, {f: round(v, 2) for f, v in R[k].items()}) for k in ("judge_on_letters", "judge_on_retellings", "gaps")]; at = 2
    for f in G:
        t = F.index(f); b = V[at]; at += 1
        for k in O[f]["edits"]:
            d = V[at] - b; at += 1; r = R["edits"].setdefault(f, {})[k] = dict(score(d[:, :5], t, gap[t]), kept=float(d[:, 5].mean()), english=float(d[:, 6].mean()))
            if f not in ok: r["moved"] = None; continue
            print(f"{f:8s} {k:48s} moved {r['moved']['mean']:5.2f} [{r['moved']['lo']:.2f}, {r['moved']['hi']:.2f}]  leak {r['leak']['mean']:.2f} [{r['leak']['lo']:.2f}, {r['leak']['hi']:.2f}]  worst {r['worst']['mean']:.2f}  kept {r['kept']:+.2f} English {r['english']:+.2f}", flush=True)
    R["means over"] = ok; R["means"] = means(R["edits"], ok); [print("mean of", ", ".join(ok), "|", k, {a: round(b, 2) for a, b in v.items()}) for k, v in R["means"].items()]
    os.makedirs(os.path.dirname(path(model, "results")), exist_ok=True); json.dump(R, open(path(model, "results", more), "w"), indent=1)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
