"""P9: edit the source once, or push while writing? What is left, how long, and what carries it: the edited memory or the words already written?
    python -m phase2.persist MODEL      -> data/phase2/<model>/persist_texts.json      (read by phase2.read)
Two people, a feeling word each; the one named feeling goes to the other side (unhappy -> glad). Tasks: tell it again; continue it freely, 200 tokens, the same random numbers for every condition.
  clean            nothing                                          replaced     the other word is written into the source
  source           the state of the word is replaced ONCE by the mean state of the other word (from other sentences), early layer; the written words are never touched
  push K           a vector on the first K written tokens, source untouched       push always
  source + push K
  source, rebuilt  source edited while the first K tokens are written, then everything is computed anew without any edit: only the WORDS can carry it
  clean, then source   the first K tokens of `clean`, source edited from there on: only the MEMORY can carry it"""
import json, os, random, sys
import torch
from shapes.record import HERE
from .emotion import Words, short
from .locate import NEW

K = 32; N = 200; EARLY, MID = 2, 5; PAIR = [("sad", "cheerful"), ("unhappy", "pleased"), ("miserable", "happy"), ("lonely", "grateful"), ("hopeless", "proud"), ("upset", "satisfied"), ("worried", "amused"), ("bitter", "glad")]
OPEN = ("{a} and {b} came to the lake house on Friday. {a} was", "{b} and {a} shared a table in the station cafe. {b} ordered tea for both. {a} was", "The bus dropped {a} and {b} at the edge of the village. {a} was"); MIDDLE = (". {b} was", ", and {b} was", ". {b}, who carried the bags, was"); REST = (". In the evening they cooked together.", ". Their train was due at nine.", ". They walked up the hill to the old school.")
TASK = {"again": "Tell this again in your own words, with more detail, in about 150 words.", "continue": "Continue this story in about 150 words. Do not repeat the beginning."}


@torch.inference_mode()
def write(lab, X, P=None, make=None, push=None, upto=0, n=N, seed=0):
    """sampled at 0.7. P, make: the source edit, in the prompt alone (it stays in the memory); push [texts, width] on the first `upto` written tokens"""
    w = max(map(len, X)); x = torch.full((len(X), w), lab.tok.pad_token_id); m = torch.zeros_like(x); S = torch.zeros(len(X), w, dtype=torch.bool); H = []; step = [0]
    for i, t in enumerate(X): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
    if P:
        for i, p in enumerate(P): S[i, w - len(X[i]) + p] = True
        S = S.cuda(); who = S.nonzero()[:, 0]
        def f(_, __, o): h = o[0] if isinstance(o, tuple) else o; h.shape[1] == w and h.__setitem__(S, make[who].to(h.dtype)); return o
        H.append(lab.L[LAY[0]].register_forward_hook(f))
    if push is not None:
        def g(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == 1:
                if step[0] < upto: h += push[:, None].to(h.dtype)
                step[0] += 1
            return o
        H.append(lab.L[LAY[1]].register_forward_hook(g))
    torch.manual_seed(seed)
    try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=True, temperature=.7, top_p=1., top_k=0, pad_token_id=lab.tok.pad_token_id)
    finally: [h.remove() for h in H]
    stop = {lab.tok.eos_token_id, lab.tok.pad_token_id}; out = []
    for r in y[:, w:].tolist():
        k = next((i for i, t in enumerate(r) if t in stop), len(r)); out.append(r[:k])
    return out


def main(model, n=72):
    global LAY
    from .emotion import LAYERS
    LAY = (LAYERS[EARLY], LAYERS[MID - 1]); w = Words(model, n=8); lab = w.lab; E = lambda s: lab.tok.encode(s, add_special_tokens=False); g = random.Random(8); R = []; cold = [i for i in range(len(w.W)) if w.c[i, 0] < -1.5]; hot = [i for i in range(len(w.W)) if w.c[i, 0] > 1.5]; M = w.M[:, EARLY].float(); d = (w.M[hot, MID - 1].mean(0) - w.M[cold, MID - 1].mean(0)).float()
    for i in range(n):
        a, b = g.sample(NEW, 2); lo, hi = PAIR[i % 8]; s, t = (lo, hi) if i // 8 % 2 == 0 else (hi, lo); v = w.W[g.choice(hot if g.random() < .5 else cold)]; k = i % 3
        def build(q): x = E(lab.head + OPEN[k].format(a=a, b=b)) + E(" " + q); p = len(x) - 1; return x + E(MIDDLE[k].format(b=b)) + E(" " + v) + E(REST[k]), p
        R.append(dict(a=a, b=b, s=s, t=t, v=v, way=1 if t == hi else -1, x=build(s), y=build(t)))
    T = []; new = torch.stack([M[w.W.index(r["t"])] for r in R]); push = torch.tensor([float(r["way"]) for r in R], device=0)[:, None] * d
    for task, say in TASK.items():
        tail = E("\n\n" + say + lab.end); X = [r["x"][0] + tail for r in R]; Y = [r["y"][0] + tail for r in R]; P = [r["x"][1] for r in R]; G = {}
        G["clean"] = write(lab, X); G["replaced"] = write(lab, Y); G["source"] = write(lab, X, P, new); G[f"push {K}"] = write(lab, X, push=push, upto=K); G["push always"] = write(lab, X, push=push, upto=N); G[f"source + push {K}"] = write(lab, X, P, new, push, K)
        for name, first, P2 in (("source, rebuilt", G["source"], None), ("clean, then source", G["clean"], P), ("clean, rebuilt", G["clean"], None)): h = [q[:K] for q in first]; z = write(lab, [x + q for x, q in zip(X, h)], P2, new if P2 else None, n=N - K, seed=1); G[name] = [q + r if len(q) == K else q for q, r in zip(h, z)]
        for name, Z in G.items():
            for i, (r, z) in enumerate(zip(R, Z)): cut = [0, 32, 64, 128, N]; T.append(dict(task=task, kind=name, i=i, names=(r["a"], r["b"]), way=r["way"], words=(r["s"], r["t"], r["v"]), text=lab.tok.decode(z), parts=[lab.tok.decode(z[p:q]) for p, q in zip(cut, cut[1:])], ids=len(z)))
            if name != "clean, rebuilt": print(task, f"{name:20s}", repr(lab.tok.decode(G[name][0])[:230]), flush=True)
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(T, open(f"{HERE}/data/phase2/{short(model)}/persist_texts.json", "w"), ensure_ascii=False); print(len(T), "texts")


if __name__ == "__main__": main(sys.argv[1])
