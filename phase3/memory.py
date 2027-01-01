"""Y1: what carries an edit: the memory of the prompt, the memory of the tokens written so far, or the tokens themselves? And if written memory loses against the prompt: was it overruled, or did it never hold the idea?
    python -m phase3.memory MODEL TASK [rows a batch]       TASK: again | continue    -> results/phase3/<model>/memory_<task>.npz, data/phase3/<model>/memory_<task>_texts.json
    python -m phase3.memory judge MODEL...                  OLMo reads the texts       -> results/phase3/<model>/memory_written.json
The written tokens Y are the SAME in all cells: once those of the clean run, once those of the run with the other word. A cell is named prompt memory | written memory:
  c clean   w the other word stands in the prompt   s one write to the word's state (P9)   m another word of the same side (control)   p clean prompt, push on every written token
  0 the prompt's memory can no longer be read, but for the system line    at / behind: the prompt's entries at the word / after it come from w, the others from c
Measures, for the text after token T: cloze (valence of the next feeling word, for the person and for the other one); nats (log-probability of 32 tokens written from w|w and from c|c); written texts"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .core import TEMP, Batch, Bench

CUTS = (4, 8, 16, 32, 64, 128); FEW = (8, 32, 128); K = 32; GO, LONG = 32, 64
MAIN = {"c|c": ("c", "c"), "w|c": ("w", "c"), "c|w": ("c", "w"), "w|w": ("w", "w"), "0|c": ("0", "c"), "0|w": ("0", "w")}
MORE = {"s|c": ("s", "c"), "c|s": ("c", "s"), "s|s": ("s", "s"), "c|m": ("c", "m"), "m|m": ("m", "m"), "c|p": ("c", "p"), "0|p": ("0", "p"), "at|c": ("at", "c"), "behind|c": ("behind", "c")}
TEXTS = ("c|c", "w|c", "c|w", "w|w", "0|c", "0|w", "c|p", "0|p", "s|s")


def nats(lo, Z, ok):
    """log-probability at the temperature of writing, summed over the tokens that count"""
    out = torch.zeros(len(Z), device=0)
    for j in range(Z.shape[1]): out += (lo[:, j].float() / TEMP).log_softmax(-1).gather(1, Z[:, j:j + 1])[:, 0] * ok[:, j]
    return out


def stack(B, M, T, names):
    """-> the conditions `names` under each other: rows, memory, whose prompt cannot be read"""
    parts, gone = [], []
    for name in names:
        p, g = {**MAIN, **MORE}[name]; col = torch.arange(B.w, device=0)[None]; where = {"at": col == B.p[:, None], "behind": col > B.p[:, None]}.get(p); parts.append((M["c" if p in ("0", "at", "behind") else p], M[g], None if where is None else (M["w"], where))); gone += [p == "0"] * B.n
    return B.tile(len(names)), B.join(parts, T), torch.tensor(gone, device=0)


def main(model, task, size=96, n=192, light=False):
    """light: the cells and cuts that 1.5B showed to matter, for the larger model"""
    t0 = time.time(); size, n = int(size), int(n); b = Bench(model, n); R, O, TX = b.R, {}, []; put = lambda k, i, v: O.setdefault(k, np.full(len(R), np.nan)).__setitem__(i, v.float().cpu().numpy()); more = [c for c in MORE if not (light and c in ("c|s", "m|m"))]; G = 6
    for task in task.split(","):
        O, TX = {}, []
        for at in range(0, n, size):
            rows = R[at:at + size]; B = Batch(b, rows, task); N = len(rows); ix = np.arange(at, at + N); two = B.tile(2); two.x = {"both": torch.cat([B.x["clean"], B.x["word"]])}; Y2 = two.write(max(CUTS) + 1, "both", same=2); H = {"c": Y2[:N], "w": Y2[N:]}
            for h, Y in H.items():
                ln = B.length(Y); put(f"{h} length", ix, ln); M = dict(c=B.memory("clean", Y), w=B.memory("word", Y), s=B.memory("clean", Y, source=True), m=B.memory("same", Y), p=B.memory("clean", Y, push=1.))
                for T in CUTS:
                    last = Y[:, T - 1]; few = T in FEW and not (light and h == "w" and T != GO); names = [*MAIN, *(more if few else ())]
                    for q in range(0, len(names), G):
                        part = names[q:q + G]; k = len(part)
                        for who in "ab" if few else "a": S, C, gone = stack(B, M, T, part); v, _ = S.cloze(C, T, last.repeat(k), who, gone); [put(f"{h} {T} {c} cloze {who}", ix, v[j * N:(j + 1) * N]) for j, c in enumerate(part)]
                    if not few: continue
                    S, C, gone = stack(B, M, T, ("c|c", "w|w")); F2 = S.write(K, C=C, T=T, last=last.repeat(2), seed=7, same=2); F = {"c": F2[:N], "w": F2[N:]}; ok = {e: (torch.arange(K, device=0)[None] <= B.length(F[e])[:, None]).float() for e in F}
                    for q in range(0, len(names), 3):
                        part = names[q:q + 3]; k = len(part)
                        for e in F: S, C, gone = stack(B, M, T, part); v = nats(S.read(C, T, torch.cat([last[:, None], F[e][:, :-1]], 1).repeat(k, 1), gone), F[e].repeat(k, 1), ok[e].repeat(k, 1)); [put(f"{h} {T} {c} nats {e}", ix, v[j * N:(j + 1) * N]) for j, c in enumerate(part)]
                    if T == GO:
                        S, C, gone = stack(B, M, T, TEXTS); z = S.write(LONG, C=C, T=T, last=last.repeat(len(TEXTS)), gone=gone, seed=3, same=len(TEXTS)); k = S.length(z)
                        TX += [dict(i=r["i"], words=h, cell=c, way=r["way"], names=(r["a"], r["b"]), begin=B.text(Y[j], T), text=B.text(z[q * N + j], int(k[q * N + j]))) for q, c in enumerate(TEXTS) for j, r in enumerate(rows) if int(ln[j]) >= T]
                del M
            print(task, at + N, "rows", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
        O["way"] = np.array([r["way"] for r in R]); d = f"{HERE}/results/phase3/{short(model)}"; os.makedirs(d, exist_ok=True); np.savez_compressed(f"{d}/memory_{task}.npz", **O); d = f"{HERE}/data/phase3/{short(model)}"; os.makedirs(d, exist_ok=True); json.dump(TX, open(f"{d}/memory_{task}_texts.json", "w"), ensure_ascii=False); table(model, task)


def share(x, ref, g=np.random.default_rng(0)):
    """mean(x) / mean(ref) over the same rows, with a bootstrap over rows"""
    k = ~(np.isnan(x) | np.isnan(ref)); x, ref = x[k], ref[k]; q = g.integers(0, len(x), (4000, len(x))); r = x[q].mean(1) / ref[q].mean(1); return [round(float(x.mean() / ref.mean()), 2), *[round(float(v), 2) for v in np.quantile(r, (.025, .975))]]


def table(model, task):
    Z = np.load(f"{HERE}/results/phase3/{short(model)}/memory_{task}.npz"); way = Z["way"]; S = {}; print(f"\n{short(model)} {task}: the whole change = words + prompt's memory + written memory (cloze)")
    for T in CUTS:
        ok = (Z["c length"] >= T) & (Z["w length"] >= T); v = lambda h, c: np.where(ok, Z[f"{h} {T} {c} cloze a"] * way, np.nan); o = v("c", "c|c"); r = S[f"parts {T}"] = dict(rows=int(ok.sum()), points=round(float(np.nanmean(v("w", "w|w") - o)), 2), **{k: share(x - o, v("w", "w|w") - o) for k, x in (("words", v("w", "c|c")), ("prompt", v("c", "w|c")), ("written memory", v("c", "c|w")))}); print("  ", T, r)
    for h in "cw":
        for T in CUTS:
            ok = Z[f"{h} length"] >= T; f = lambda c, m, s=1: np.where(ok, (Z[f"{h} {T} {c} {m}"] - Z[f"{h} {T} {'0|c' if c[0] == '0' else 'c|c'} {m}"]) * s, np.nan); ref = f("w|w", "cloze a", way); r = S[f"{h} {T}"] = dict(rows=int(ok.sum()), full=round(float(np.nanmean(ref)), 2), cloze={c: share(f(c, "cloze a", way), ref) for c in (*MAIN, *MORE) if f"{h} {T} {c} cloze a" in Z and c not in ("c|c", "0|c", "w|w")}); MO = [c for c in (*MAIN, *MORE) if f"{h} {T} {c} nats w" in Z]
            if MO: r["other person, points"] = {c: round(float(np.nanmean(np.abs(f(c, "cloze b")))), 2) for c in MO if c not in ("c|c", "0|c")}; r["fidelity"] = {c: share(f(c, "nats w"), f("w|w", "nats w")) for c in MO if c not in ("c|c", "w|w")}; r["nats of 32 tokens, w|w over c|c"] = round(float(np.nanmean(f("w|w", "nats w"))), 1)
    json.dump(S, open(f"{HERE}/results/phase3/{short(model)}/memory_{task}.json", "w"), indent=1)
    for k, r in S.items():
        if k.startswith("parts"): continue
        print(f"\n{model[-14:]} {task}: words {k[0]}, T {k[2:]}, {r['rows']} rows, full effect {r['full']}", *(f"\n   {m:9s}" + "  ".join(f"{c} {v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for c, v in r[m].items()) for m in ("cloze", "fidelity") if m in r), "\n   other    " + str(r["other person, points"]) if "fidelity" in r else "")


def judge(*models):
    from phase2.read import Reader
    J = Reader()
    for model in models:
        O = {}
        for task in ("again", "continue"):
            T = json.load(open(f"{HERE}/data/phase3/{short(model)}/memory_{task}_texts.json")); d, _ = J.feel([(t["text"] or "-", t["names"][0]) for t in T]); V = {(t["words"], t["cell"], t["i"]): v for t, v in zip(T, d)}; I = sorted({t["i"] for t in T}); way = {t["i"]: t["way"] for t in T}
            x = np.array([way[i] * (V.get(("w", "c|c", i), np.nan) - V.get(("c", "c|c", i), np.nan)) for i in I]); y = np.array([way[i] * (V.get(("w", "w|w", i), np.nan) - V.get(("c", "c|c", i), np.nan)) for i in I]); O[f"{task}, words alone"] = dict(whole_change=round(float(np.nanmean(y)), 2), share=share(x, y)); print(f"\n{short(model)} {task}: the words alone (written under the other word, all memory clean)", O[f"{task}, words alone"])
            for h in "cw":
                f = lambda c: np.array([way[i] * (V.get((h, c, i), np.nan) - V.get((h, "0|c" if c[0] == "0" else "c|c", i), np.nan)) for i in I]); ref = f("w|w"); r = O[f"{task}, words {h}"] = {}
                for c in TEXTS:
                    if c in ("c|c", "0|c"): continue
                    x = f(c); x = x[~np.isnan(x)]; q = x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].mean(1); r[c] = dict(points=[round(float(x.mean()), 2), *[round(float(v), 2) for v in np.quantile(q, (.025, .975))], len(x)], share=share(f(c), ref))
                print(f"\n{short(model)} {task}, words {h}, written after token {GO}", *(f"\n   {c:5s} points {v['points']}  share {v['share']}" for c, v in r.items()), flush=True)
        json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/memory_written.json", "w"), indent=1)


if __name__ == "__main__": judge(*sys.argv[2:]) if sys.argv[1] == "judge" else main(*sys.argv[1:])
