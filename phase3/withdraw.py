"""Y4: one write to the source, T tokens written, then the source is clean again. What is left, in the next words and 80 tokens later?
    python -m phase3.withdraw MODEL TASK,... [rows a batch] [rows]      -> results/phase3/<model>/withdraw.npz, data/phase3/<model>/withdraw_texts.json
    python -m phase3.withdraw judge MODEL                                -> results/phase3/<model>/withdraw.json
  stays        the edit stays                                             words s, s|s
  kept         source clean again, what was written keeps its memory       words s, c|s
  words only   source clean again, memory of the written tokens rebuilt    words s, c|c
  push, kept   no write to the source; a push on the T written tokens, then none; its words and memory stay       words p, c|p
  clean        nothing at any time                                         words c, c|c"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .core import Batch, Bench
from .memory import share

CUTS = (32, 64); AFTER = 80; WAYS = ("clean", "stays", "kept", "words only", "push, kept"); BANDS = {"layers 0-7": range(0, 8), "layers 8-13": range(8, 14), "layers 14-20": range(14, 21), "layers 21-27": range(21, 28)}


def main(model, tasks, size=32, n=192):
    t0 = time.time(); size, n = int(size), int(n); b = Bench(model, n, seed=21); O, TX = {}, []; put = lambda k, i, v: O.setdefault(k, np.full(n, np.nan)).__setitem__(i, v.float().cpu().numpy())
    for task in tasks.split(","):
        for at in range(0, n, size):
            rows = b.R[at:at + size]; B = Batch(b, rows, task); N = len(rows); ix = np.arange(at, at + N); L = max(CUTS) + 1; Y = dict(c=B.write(L), s=B.write(L, source=True), p=B.write(L, push=lambda t: 1.)); M = {("c", "c"): B.memory("clean", Y["c"]), ("s", "s"): B.memory("clean", Y["s"], source=True), ("s", "c"): B.memory("clean", Y["s"]), ("p", "p"): B.memory("clean", Y["p"], push=1.)}
            for q, y in Y.items(): put(f"{task} length {q}", ix, B.length(y))
            for T in CUTS:
                cut = {"clean": ("c", ("c", "c"), ("c", "c")), "stays": ("s", ("s", "s"), ("s", "s")), "kept": ("s", ("s", "c"), ("s", "s")), "words only": ("s", ("s", "c"), ("s", "c")), "push, kept": ("p", ("c", "c"), ("p", "p"))}; k = len(WAYS); S = B.tile(k); last = torch.cat([Y[cut[c][0]][:, T - 1] for c in WAYS]); P = [(M[cut[c][1]], M[cut[c][2]], None) for c in WAYS]
                for who in "ab": v, _ = S.cloze(S.join(P, T), T, last, who); [put(f"{task} {T} {c} cloze {who}", ix, v[j * N:(j + 1) * N]) for j, c in enumerate(WAYS)]
                C = B.join(P, T); Z = S.write(AFTER, C=C, T=T, last=last, seed=3, same=k); ln = S.length(Z); [put(f"{task} {T} {c} after", ix, ln[j * N:(j + 1) * N]) for j, c in enumerate(WAYS)]
                v, _ = S.cloze(C, T + AFTER, Z[:, -1]); [put(f"{task} {T} {c} later", ix, v[j * N:(j + 1) * N]) for j, c in enumerate(WAYS)]
                TX += [dict(task=task, cut=T, way_=c, i=r["i"], way=r["way"], names=(r["a"], r["b"]), begin=B.text(Y[cut[c][0]][i], T), text=B.text(Z[j * N + i], int(ln[j * N + i]))) for j, c in enumerate(WAYS) for i, r in enumerate(rows) if min(int(B.length(Y[q])[i]) for q in "cs") >= T]
                a, e = M["s", "c"], M["s", "s"]; pick = {c: [e[l] if l in r else a[l] for l in range(len(a))] for c, r in BANDS.items()}; pick["keys"] = [(e[l][0], a[l][1]) for l in range(len(a))]; pick["values"] = [(a[l][0], e[l][1]) for l in range(len(a))]; R = B.tile(len(pick)); v, _ = R.cloze(R.join([(a, g, None) for g in pick.values()], T), T, Y["s"][:, T - 1].repeat(len(pick))); [put(f"{task} {T} {c}", ix, v[j * N:(j + 1) * N]) for j, c in enumerate(pick)]
            del M; print(task, at + N, "rows", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
    O["way"] = np.array([r["way"] for r in b.R]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/withdraw.npz", **O); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/withdraw_texts.json", "w"), ensure_ascii=False); cloze(model)


def cloze(model):
    Z = np.load(f"{HERE}/results/phase3/{short(model)}/withdraw.npz"); tasks = [t for t in ("again", "continue") if f"{t} length c" in Z]; way = Z["way"]; O = {}
    for T in CUTS:
        for name, ts in [*((t, [t]) for t in tasks), ("both", tasks)]:
            w = np.concatenate([way] * len(ts)); base = lambda m, end: np.concatenate([np.where((Z[f"{t} length c"] >= T) & (Z[f"{t} length s"] >= T) & (np.all([Z[f"{t} {T} {c} after"] >= AFTER for c in WAYS], 0) if end else True), Z[f"{t} {T} clean {m}"], np.nan) for t in ts]); val = lambda k: np.concatenate([Z[f"{t} {T} {k}"] for t in ts])
            d = lambda c, m, end=False: (val(f"{c} {m}") - base(m, end)) * w; ref, late = d("stays", "cloze a"), d("stays", "later", True); r = O[f"{name} {T}"] = dict(points=round(float(np.nanmean(ref)), 2), rows=int((~np.isnan(ref)).sum()), now={c: share(d(c, "cloze a"), ref) for c in WAYS[2:]}, memory_adds=share(d("kept", "cloze a") - d("words only", "cloze a"), ref), later_points=round(float(np.nanmean(late)), 2), later_rows=int((~np.isnan(late)).sum()), later={c: share(d(c, "later", True), late) for c in WAYS[2:]}, other_person={c: round(float(np.nanmean(np.abs(d(c, "cloze b")))), 2) for c in WAYS[1:]})
            wo = d("words only", "cloze a"); gain = d("kept", "cloze a") - wo; r["of what the memory adds"] = {c: share((val(c) - base("cloze a", False)) * w - wo, gain) for c in (*BANDS, "keys", "values")}; print(f"\n{short(model)} {name}, withdrawn after {T}", *(f"\n   {k}: {v}" for k, v in r.items()), flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/withdraw_cloze.json", "w"), indent=1)


def judge(model):
    from phase2.read import Reader, boot
    J = Reader(); T = json.load(open(f"{HERE}/data/phase3/{short(model)}/withdraw_texts.json")); d = J.feel([(t["text"] or "-", t["names"][0]) for t in T])[0]; V = {(t["task"], t["cut"], t["way_"], t["i"]): v for t, v in zip(T, d)}; way = {t["i"]: t["way"] for t in T}; O = {}; tasks = sorted({t["task"] for t in T}); I = sorted(way)
    for c in CUTS:
        for name, ts in [*((t, [t]) for t in tasks), ("both", tasks)]:
            f = lambda k: np.array([(V.get((t, c, k, i), np.nan) - V.get((t, c, "clean", i), np.nan)) * way[i] for t in ts for i in I]); ref = f("stays"); r = O[f"{name} {c}"] = {k: dict(points=boot(f(k)), share=share(f(k), ref)) for k in WAYS[1:]}; r["kept minus words only"] = boot(f("kept") - f("words only")); print(f"\n{short(model)} {name}, written in the {AFTER} tokens after {c}", *(f"\n   {k}: {v}" for k, v in r.items()), flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/withdraw.json", "w"), indent=1)


if __name__ == "__main__": dict(judge=judge, cloze=cloze).get(sys.argv[1], lambda *a: main(sys.argv[1], *a))(*sys.argv[2:])
