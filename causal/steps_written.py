"""Does a step of the chosen size show in what the model WRITES, and not only in its answer to a question about the sentence? (N17, after N16 showed that the two can come apart)
    python -m causal.steps_written write MODEL    -> data/causal/<model>/steps_written.json
    python -m causal.steps_written judge MODEL    -> results/causal/<model>/steps_written.json      OLMo-2-7B reads the scales; months and weekdays need no judge

"Anna from Paris was born in May." + `again` (say it in your own words) or `next` (the next two sentences of the story; scales only). The edit acts on the state of the value's word alone, on the prompt alone; layer and knob are those chosen in results/causal/halfway_<model>.json on the model's answers. Nothing is chosen here.
  months, weekdays   share of texts with the wanted value and no other, among those whose unedited text names the old value and whose text about the wanted one names that
  scales             1 - |reading - wanted| / |before - wanted|, summed over the sentences: 1 = reads like the text about the wanted value, 0 = as if nothing was done. wanted: the model's own unedited text about the wanted value
  kept               name and city still there (`again`)"""
import json, os, sys
import numpy as np
from shapes.concepts import BY_NAME
from shapes.record import HERE
from shapes.steer import CITIES, NAMES, TASK

ASKS = dict(again="Say this again in your own words, in one sentence.", next="Write the next two sentences of this story."); KINDS = ("vector", "scaled", "steps"); STEPS = (1, 3, -3); EACH = 8
short = lambda m: m.split("/")[-1]; path = lambda m, k: f"{HERE}/{k}/causal/{short(m)}/steps_written.json"


def generate(lab, X, at, edit=None, n=56, size=96):
    """X: prompts as token lists; at: the place of the value in each; edit(h) on its state behind a layer: (layer, f)"""
    import torch
    out = []
    for i in range(0, len(X), size):
        B = X[i:i + size]; w = max(map(len, B)); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); col = torch.tensor([w - len(t) + p for t, p in zip(B, at[i:i + size])], device=0); row = torch.arange(len(B), device=0); H = None
        for j, t in enumerate(B): x[j, w - len(t):] = torch.tensor(t); m[j, w - len(t):] = 1
        if edit:
            def f(_, __, o, e=edit[1]):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] == w: h[row, col] = e(h[row, col].float()).to(h.dtype)
                return o
            H = lab.L[edit[0]].register_forward_hook(f)
        try:
            with torch.inference_mode(): y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)
        finally: H and H.remove()
        out += lab.tok.batch_decode(y[:, w:], skip_special_tokens=True)
    return out


def write(model):
    from shapes.steer import Lab
    from .halfway import Parts, maker
    lab = Lab(model); S = json.load(open(f"{HERE}/results/causal/halfway_{short(model)}.json")); E = lambda s: lab.tok.encode(s, add_special_tokens=False); O = dict(model=model, texts=[])
    for c in TASK:
        B = Parts(lab, c); P = [p for p in lab.prompts(c, "test", EACH) if p[4] == 0]; make = maker(B.H, B.V, B.c, {}); edits = {k: (S[c][k]["layer"], make(k, S[c][k]["layer"], S[c][k]["knob"] if k != "target" else tuple(S[c][k]["knob"]))) for k in KINDS}
        for task, ask in ASKS.items():
            if task == "next" and B.ring: continue
            tail = E(". " + ask + lab.end); keep = lambda s: [i for i, p in enumerate(P) if s is None or B.ring or 0 <= p[3] + s < B.V]
            for kind, s in [("none", None)] + [(k, s) for k in KINDS for s in STEPS]:
                I = keep(s); l, e = edits.get(kind, (0, None)); T = generate(lab, [P[i][0][:P[i][1] + 1] + tail for i in I], [P[i][1] for i in I], None if kind == "none" else (l, lambda h: e(h, s)))
                O["texts"] += [dict(concept=c, task=task, kind=kind, step=s, sentence=i // B.V, value=P[i][3], source=lab.tok.decode(P[i][0][P[i][2][0]:P[i][1] + 1]).strip(), text=t.strip()) for i, t in zip(I, T)]
            a = [x for x in O["texts"] if x["concept"] == c and x["task"] == task and x["sentence"] == 0]; print(c, task, "|", a[1]["source"], *("\n    " + f"{x['kind']} {x['step']}: {x['text'][:150]!r}" for x in a if x["value"] == 1 and x["step"] in (None, 1)), flush=True)
    os.makedirs(os.path.dirname(path(model, "data")), exist_ok=True); json.dump(O, open(path(model, "data"), "w"), ensure_ascii=False, indent=0)


def named(text, values):
    """which of the values stand in the text, as whole words, the plural too (on Tuesdays)"""
    import re
    return {i for i, v in enumerate(values) if re.search(rf"\b{v}s?\b", text)}


def table(R, read, B=4000):
    """R: rows of one concept and task; read(row) -> set of values (ring) or a number. -> {kind: {step: score, interval over sentences, kept}}"""
    c = BY_NAME[R[0]["concept"]]; V = len(c.values); base = {(r["sentence"], r["value"]): read(r) for r in R if r["kind"] == "none"}; O = {}; g = np.random.default_rng(0); D = {}
    for r in R:
        if r["kind"] == "none": continue
        v, s = r["value"], r["sentence"]; w = (v + r["step"]) % V if c.cyclic else v + r["step"]; a, b = base[s, v], base[s, w]
        if c.cyclic: x = (float(read(r) == {w}), 1.) if a == {v} and b == {w} else (0., 0.)
        else: x = (abs(a - b) - abs(read(r) - b), abs(a - b))
        who = [n for n in (*NAMES, *CITIES) if n in r["source"]]; D.setdefault((r["kind"], r["step"]), []).append((s, *x, all(n in r["text"] for n in who)))
    for (k, s), L in D.items():
        A = np.array(L, float); S = sorted(set(A[:, 0])); M = np.array([A[A[:, 0] == q, 1:3].sum(0) for q in S]); Z = M[g.integers(0, len(S), (B, len(S)))].sum(1); z = Z[:, 0] / np.maximum(Z[:, 1], 1e-9)
        O.setdefault(k, {})[f"{s:+d}"] = dict(score=float(M[:, 0].sum() / max(M[:, 1].sum(), 1e-9)), lo=float(np.quantile(z, .025)), hi=float(np.quantile(z, .975)), n=int(len(A) if not c.cyclic else A[:, 2].sum()), kept=float(A[:, 3].mean()))
    return O


def judge(model):
    from behave.olmo import ASK, Judge
    from shapes.texts import WHAT
    T = json.load(open(path(model, "data")))["texts"]; q = lambda r: ASK["degree"].format(t=r["text"], w=WHAT[r["concept"]][0], lo=WHAT[r["concept"]][1], hi=WHAT[r["concept"]][2]); Q = {}; [Q.setdefault(q(r), len(Q)) for r in T if r["concept"] in WHAT]
    P = Judge().read(list(Q)); m = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); read = lambda r: named(r["text"], BY_NAME[r["concept"]].values) if BY_NAME[r["concept"]].cyclic else m[Q[q(r)]]; O = dict(model=model, judge="OLMo-2-7B, mean digit, for the scales; words for months and weekdays", split="test sentences", sentences=EACH)
    for c, t in dict.fromkeys((r["concept"], r["task"]) for r in T):
        R = [r for r in T if (r["concept"], r["task"]) == (c, t)]; O.setdefault(c, {})[t] = X = table(R, read); base = [r for r in R if r["kind"] == "none"]
        if not BY_NAME[c].cyclic: y = np.array([m[Q[q(r)]] for r in base]); v = np.array([r["value"] for r in base]); O[c][t + ": unedited readings by value"] = [round(float(y[v == i].mean()), 2) for i in sorted(set(v))]; print(c, t, "unedited, by value:", O[c][t + ": unedited readings by value"])
        for k in KINDS: print(f"{c:12s} {t:6s} {k:7s} " + "  ".join(f"{s}: {x['score']:5.2f} [{x['lo']:.2f}, {x['hi']:.2f}]" for s, x in X[k].items()) + f"  n {min(x['n'] for x in X[k].values())}  kept {np.mean([x['kept'] for x in X[k].values()]):.2f}", flush=True)
    os.makedirs(os.path.dirname(path(model, "results")), exist_ok=True); json.dump(O, open(path(model, "results"), "w"), indent=1)


if __name__ == "__main__": globals()[sys.argv[1]](sys.argv[2])
