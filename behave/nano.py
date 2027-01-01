"""The same benchmark on Mistral 5 Nano, as far as its server allows: a vector pushed from the first token of the answer on, at a strength that the request names. No gate and no reader of ours run inside that engine, so this tests calibration (one fixed strength, curve, curve that knows the start), not feedback.
    python -m behave.nano vectors      data/behave/nano_vectors (lines through the word centroids of the recordings, averaged over four orders), for: ./qenano up --vectors DIR
    python -m behave.nano pilot        `fit` sources: response to signed strength at two blocks          python -m behave.nano layers
    python -m behave.nano calibrate    `calibration` sources at the chosen block
    python -m behave.nano final        `final` sources: three ways to choose the strength
The start is the reading of the source by the reader inside Qwen2.5-7B (`start` in its final.jsonl); Nano, who judges, is not asked for it. Nano writes and Nano judges here: a weakness, see the note."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from shapes.concepts import BY_NAME
from shapes.nano import write
from shapes.texts import post
from . import items
from .control import Curve, StartCurve
from .fit import damage, level
from .items import CONCEPTS, HERE, NOT, TARGETS

NAME = "Mistral-5-Nano"; OUT, RES = f"{HERE}/data/behave/{NAME}", f"{HERE}/results/behave/{NAME}"; BLOCKS = (20, 26, 30); STEPS = (-10, -6, -3, 3, 6, 10); VEC = f"{HERE}/data/behave/nano_vectors"


def vectors():
    Z = np.load(f"{HERE}/data/{NAME}-mean.npz"); L = [round(d * 40) - 1 for d in Z["layers"].tolist()]; os.makedirs(VEC, exist_ok=True); got = []
    from shapes.sae import SAE
    for b in BLOCKS:
        i = int(np.abs(np.array(L) - b).argmin()); b = L[i]; X = {c: Z[c][:, :, 0, i].astype(np.float64) for c in CONCEPTS}; size = np.median(np.linalg.norm(np.concatenate([x.reshape(-1, 3072) for x in X.values()]), axis=1))
        try: gain = SAE(b).cfg["gain"]
        except Exception as e: gain = None; print(f"block {b}: no gain known ({type(e).__name__}), left out"); continue
        for c, x in X.items(): m = x.mean(0); t = np.linspace(-1, 1, len(BY_NAME[c].values)); v = (t[:, None] * (m - m.mean(0))).sum(0); write(f"{VEC}/{c}_b{b}", v / np.linalg.norm(v) * size / 10 / gain, b, c); got.append(f"{c}_b{b}")
    json.dump(got, open(f"{VEC}/../nano_vectors.json", "w")); print(len(got), "vectors:", got)


def tell(r):
    for k in range(3):
        try: return post(dict(model="qenano", messages=[dict(role="user", content=r["body"])], max_tokens=220, temperature=.7, top_p=.9, seed=1 + r["seed"], reasoning_effort="low", thinking_budget=1, steering=dict(vector=r["vector"], scale=r["u"], start="answer") if r.get("u") else False)).strip()
        except Exception as e: err = e; time.sleep(2)
    print("no answer:", err); return ""


def go(R, stage):
    from .judge import main as judge
    t = time.time()
    with ThreadPoolExecutor(32) as e: T = list(e.map(tell, R))
    os.makedirs(OUT, exist_ok=True); p = f"{OUT}/{stage}.jsonl"
    with open(p, "w") as f: [f.write(json.dumps({**{k: v for k, v in r.items() if k != "body"}, "text": x}, ensure_ascii=False) + "\n") for r, x in zip(R, T)]
    print(f"{stage}: {len(R)} texts in {time.time() - t:.0f} s", flush=True); judge(p); print(f"judged, {time.time() - t:.0f} s", flush=True)


def rows(d, seed, method, **k): return dict(id=d["id"], concept=d["concept"], split=d["split"], family=d["family"], seed=seed, method=method, target=k.pop("target", None), source_text=d["text"], body=f"{d['text']}\n\n{d['ask']} {NOT[d['concept']]}", **k)


def of(c, split): return [d for d in items.load()[1] if d["concept"] == c and d["split"] == split]


def pilot():
    V = json.load(open(f"{VEC}/../nano_vectors.json")); R = []
    for c in CONCEPTS:
        F = of(c, "fit")[:8]; R += [rows(d, s, "none") for d in F for s in (0, 1)] + [rows(d, 0, "push", vector=v, layer=int(v.split("_b")[1]), u=u) for v in V if v.startswith(c) for d in F for u in STEPS]
    go(R, "pilot")


def read(stage): return [json.loads(l) for l in open(f"{RES}/{stage}.jsonl")]


def layers():
    R = read("pilot"); B = {(r["id"], r["seed"]): r for r in R if r["method"] == "none"}; O = {}
    for c in CONCEPTS:
        d0 = np.mean([d for (i, s), r in B.items() if r["concept"] == c and s == 1 and (d := damage(r, B[i, 0])) is not None]); best = None
        for v in sorted({r["vector"] for r in R if r["concept"] == c and r["method"] == "push"}):
            P = {u: dict(y=np.mean([level(r["y"]) for r in Q if r["y"] is not None]), d=np.mean([x for r in Q if (x := damage(r, B[r["id"], 0])) is not None] or [9.]), e=np.mean([r["english"] for r in Q if r["english"] is not None] or [0])) for u in STEPS if (Q := [r for r in R if r.get("vector") == v and r["u"] == u])}; safe = lambda s: next((u for u in sorted((u for u in P if u * s > 0), key=abs, reverse=True) if P[u]["d"] <= d0 + 1.25 and P[u]["e"] >= 7), 3 * s); lo, hi = safe(-1), safe(1); span = P[hi]["y"] - P[lo]["y"]; print(c, v, {u: (round(p["y"], 1), round(p["d"], 2)) for u, p in P.items()}, f"span {span:.1f}", flush=True)
            if best is None or span > best[0]: best = (float(span), v, lo, hi)
        O[c] = dict(vector=best[1], low=best[2], high=best[3], span_on_fit=best[0])
    json.dump(O, open(f"{HERE}/behave/settings_{NAME}.json", "w"), indent=1); print(O)


def calibrate():
    S = json.load(open(f"{HERE}/behave/settings_{NAME}.json")); R = []
    for c in CONCEPTS: q = S[c]; R += [rows(d, 0, "none", u=0) for d in of(c, "calibration")] + [rows(d, 0, "curve", vector=q["vector"], u=x * f) for d in of(c, "calibration") for x in (q["low"], q["high"]) for f in (.25, .5, .75, 1.)]
    go(R, "calibrate")


def starts():
    O = {}
    for s in ("calibrate", "final"):
        for l in open(f"{HERE}/results/behave/Qwen2.5-7B-Instruct/{s}.jsonl"): r = json.loads(l); O[r["id"]] = r["start"]
    return O


def final():
    S = json.load(open(f"{HERE}/behave/settings_{NAME}.json")); K = [r for r in read("calibrate") if r["y"] is not None]; st = starts(); R = []
    if os.path.exists(f"{OUT}/final.jsonl"): raise SystemExit("the final run is made once")
    for c in CONCEPTS:
        q = S[c]; P = [r for r in K if r["concept"] == c]; u, y = [r["u"] for r in P], [level(r["y"]) for r in P]; C, D = Curve(u, y), StartCurve(u, y, [st[r["id"]] for r in P]); near = lambda v: round(float(np.clip(v, q["low"], q["high"])), 2); print(c, [round(C.inverse(t)[0], 1) for t in TARGETS], f"reach {C.y.min():.1f} to {C.y.max():.1f}", flush=True)
        for d in of(c, "final"):
            R += [rows(d, s, "none") for s in (0, 1)]
            for t in TARGETS:
                W = {"fixed": .6 * (q["high"] if t > 4.5 else q["low"] if t < 4.5 else 0), "curve, always open": C.inverse(t)[0], "curve+start, always open": D.inverse(t, st[d["id"]])[0]}
                R += [rows(d, s, m, target=t, vector=q["vector"], u=near(v), start=st[d["id"]], supported=C.inverse(t)[1]) for m, v in W.items() for s in ((0,) if m == "fixed" else (0, 1))]
    go(R, "final")


if __name__ == "__main__": globals()[sys.argv[1]]()
