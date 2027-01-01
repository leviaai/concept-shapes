"""Do the mixtures of causal/levers.py change what the model writes, or only how it answers the questions they were made from? (N16)
    python -m causal.written write MODEL    32 test letters a trait (label 0), said again in the model's own words while the edit acts on the letter -> data/causal/<model>/written.json
    python -m causal.written judge MODEL    Nano reads every text for all five traits, without knowing the edit -> results/causal/<model>/written.json

  moved   shift of the trait, in gaps: 1 = the distance between unedited retellings of letters with label 1 and with label 0      leak, worst   mean and largest |shift| of the other four, points of 9
  random  a push of the length and at the layer of the plain vector: what any push of that size does
Intervals: letters drawn again, 4000 times. The edits and their strengths are those of levers.py, chosen on validation letters by the model's own answers; nothing is chosen here"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from shapes.protect import F, READ
from shapes.record import HERE

EACH = 32; KINDS = ("mean", "split", "ask", "mixture of vectors, Fisher", "mixture of all, Fisher", "mixture of all, Fisher, letter by letter", "mixture of all but the questions, Fisher"); short = lambda m: m.split("/")[-1]; path = lambda m, k: f"{HERE}/{k}/causal/{short(m)}/written.json"


def write(model):
    import torch
    from shapes.protect import Letters
    from shapes.steer import Lab
    lab = Lab(model); B = Letters(lab); P = torch.load(f"{HERE}/data/causal/levers_{short(model)}.pt"); T = B.sets["test"]; O = dict(all=dict(ids=T, none=B.retell(T))); g = torch.Generator().manual_seed(0)
    for t, f in enumerate(F):
        I = [T[i] for i in np.random.default_rng(t).permutation(len(T)) if B.y[T[i], t] == 0][:EACH]; none = dict(zip(T, O["all"]["none"])); O[f] = dict(ids=I, none=[none[i] for i in I], edits={})
        E = {k: P[f][k]["push"] for k in KINDS if k in P[f]}; l, d = max(P[f]["mean"]["push"].items(), key=lambda v: v[1].norm()); z = torch.randn(d.shape, generator=g); E["random"] = {l: z / z.norm() * d.norm()}
        for k, push in E.items(): L = tuple(push); O[f]["edits"][k] = B.retell(I, L, tuple((lambda h, d=push[l].cuda(): h + d) for l in L))
        print(f, {k: v[0][:60] for k, v in O[f]["edits"].items()}, flush=True)
    os.makedirs(os.path.dirname(path(model, "data")), exist_ok=True); json.dump(O, open(path(model, "data"), "w"), ensure_ascii=False)


def score(D, t, gap, B=4000):
    """D [letters, five traits]: rating with the edit minus without, NaN = not readable"""
    o = [j for j in range(5) if j != t]; f = lambda x: (lambda m: (m[t] / gap, np.abs(m[o]).mean(), np.abs(m[o]).max()))(np.nanmean(x, 0)); g = np.random.default_rng(0); Z = np.array([f(D[g.integers(0, len(D), len(D))]) for _ in range(B)]); lo, hi = np.quantile(Z, (.025, .975), axis=0); v = f(D)
    return dict(n=len(D), shift=dict(zip(F, np.nanmean(D, 0).round(3).tolist())), **{k: dict(mean=float(v[i]), lo=float(lo[i]), hi=float(hi[i])) for i, k in enumerate(("moved", "leak", "worst"))})


def judge(model):
    from shapes.texts import ask
    O = json.load(open(path(model, "data"))); Y = np.array([[json.loads(l)[f] for f in F] for l in open(f"{HERE}/texts/messages.jsonl")], float); texts = list(dict.fromkeys(t for v in [O["all"]["none"], *(x for f in F for x in O[f]["edits"].values())] for t in v)); J = [(t, f) for t in texts for f in F]; np.random.default_rng(0).shuffle(J)

    def one(j): m = re.search(r"RATING\s*=\s*(\d)", ask(f'A message:\n"{j[0]}"\n\n{READ[j[1]]}\nAnswer with exactly one line: RATING=digit', 20, 0.) or ""); return float(m[1]) if m else float("nan")
    with ThreadPoolExecutor(64) as e: V = dict(zip(map(tuple, J), e.map(one, J)))
    rate = lambda T: np.array([[V[t, f] for f in F] for t in T]); A, y = rate(O["all"]["none"]), Y[O["all"]["ids"]]; gap = [float(np.nanmean(A[y[:, j] == 1, j]) - np.nanmean(A[y[:, j] == 0, j])) for j in range(5)]; R = dict(model=model, judge="Mistral-5-Nano", split="test letters of texts/messages.jsonl", unreadable=float(np.isnan(list(V.values())).mean()), gaps=dict(zip(F, gap)), edits={}); print("gaps:", {f: round(g, 1) for f, g in zip(F, gap)})
    for t, f in enumerate(F):
        b = rate(O[f]["none"])
        for k, T in O[f]["edits"].items(): r = R["edits"].setdefault(f, {})[k] = score(rate(T) - b, t, gap[t]); print(f"{f:8s} {k:44s} moved {r['moved']['mean']:5.2f} [{r['moved']['lo']:.2f}, {r['moved']['hi']:.2f}]  leak {r['leak']['mean']:.2f} [{r['leak']['lo']:.2f}, {r['leak']['hi']:.2f}]  worst {r['worst']['mean']:.2f}", flush=True)
    K = [k for k in (*KINDS, "random") if all(k in R["edits"][f] for f in F)]; R["five traits"] = {k: {q: float(np.mean([R["edits"][f][k][q]["mean"] for f in F])) for q in ("moved", "leak", "worst")} for k in K}; [print("five traits", k, {a: round(b, 2) for a, b in v.items()}) for k, v in R["five traits"].items()]
    os.makedirs(os.path.dirname(path(model, "results")), exist_ok=True); json.dump(R, open(path(model, "results"), "w"), indent=1)


if __name__ == "__main__": globals()[sys.argv[1]](sys.argv[2])
