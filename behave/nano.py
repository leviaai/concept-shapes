"""The same benchmark on Mistral 5 Nano, as far as its server allows: a vector pushed from the first token of the answer on, at a strength that the request names. No gate and no reader of ours run inside that engine, so the calibrated strengths here are always on. The server has a feedback of its own (`level`): at every token the state is pushed only as far as it is below a set point; calibrated in the same way, it stands for the feedback controller.
    python -m behave.nano vectors      data/behave/nano_vectors, then `levels` (lines through the word centroids of the recordings, averaged over four orders), for: ./qenano up --vectors DIR
    python -m behave.nano pilot        `fit` sources: response to signed strength at three blocks (a first try with strengths up to 10 at blocks 26 and 30 hardly moved anything: pilot_weak.jsonl)          python -m behave.nano layers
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
from .fit import at, damage, level, safe
from .items import CONCEPTS, HERE, NOT, TARGETS

NAME = "Mistral-5-Nano"; OUT, RES = f"{HERE}/data/behave/{NAME}", f"{HERE}/results/behave/{NAME}"; BLOCKS = (20, 26, 30); HOLD = (-16, -8, -3, 3, 8, 16); STEPS = (-40, -20, 20, 40); VEC = f"{HERE}/data/behave/nano_vectors"


def vectors():
    Z = np.load(f"{HERE}/data/{NAME}-mean.npz"); L = [round(d * 40) - 1 for d in Z["layers"].tolist()]; os.makedirs(VEC, exist_ok=True); got = []
    from shapes.sae import SAE
    for b in BLOCKS:
        i = int(np.abs(np.array(L) - b).argmin()); b = L[i]; X = {c: Z[c][:, :, 0, i].astype(np.float64) for c in CONCEPTS}; size = np.median(np.linalg.norm(np.concatenate([x.reshape(-1, 3072) for x in X.values()]), axis=1))
        try: gain = SAE(b).cfg["gain"]
        except Exception as e: gain = None; print(f"block {b}: no gain known ({type(e).__name__}), left out"); continue
        for c, x in X.items(): m = x.mean(0); t = np.linspace(-1, 1, len(BY_NAME[c].values)); v = (t[:, None] * (m - m.mean(0))).sum(0); write(f"{VEC}/{c}_b{b}", v / np.linalg.norm(v) * size / 10 / gain, b, c); got.append(f"{c}_b{b}")
    json.dump(got, open(f"{VEC}/../nano_vectors.json", "w")); print(len(got), "vectors:", got)


def mixing(b):
    """how the next block mixes the three streams behind block b, and how much of an added vector arrives there (see nano_model.py)"""
    import torch
    from safetensors import safe_open
    from shapes.nano_model import MODEL, blocks
    ix = json.load(open(MODEL + "/consolidated.safetensors.index.json"))["weight_map"]; P = blocks(); sg = lambda k: torch.sigmoid(safe_open(f"{MODEL}/{ix[k]}", "pt").get_tensor(k).float()); m = sg(f"layers.{P[b + 1][0]}.attention_connection.reader.read_logit"); i, _, f, j = P[b]; w = 2 * sg(f"layers.{j}.ffn_connection.writer.write_logit" if f else f"layers.{i}.attention_connection.writer.write_logit"); return m.tolist(), float((m * w).sum())


def levels():
    """for the server's own feedback (`level`: at every token only what is missing up to a set point of the state): the same vectors and their opposites, each with a scale of set points.
    Level 0: two standard deviations below the mean projection of the recorded sentences, so that hardly a token is pushed; level 1: the mean; one level is two standard deviations"""
    import gguf
    Z = np.load(f"{HERE}/data/{NAME}-mean.npz"); L = [round(d * 40) - 1 for d in Z["layers"].tolist()]
    for n in [v for v in json.load(open(f"{VEC}/../nano_vectors.json")) if not v.startswith("less")]:
        c, b = n.split("_b"); b = int(b); T = gguf.GGUFReader(f"{VEC}/{n}.gguf").tensors; v = next(np.array(t.data) for t in T if t.name == f"direction.{b}").astype(np.float64); m, g = mixing(b); X = np.concatenate([Z[q][:, :, :, L.index(b)].reshape(-1, 3072) for q in CONCEPTS]).astype(np.float64) @ v; mean, sd = float(X.mean()), float(X.std()); write(f"{VEC}/less-{n}", -v, b, f"less {c}")
        for name, s in ((n, 1), (f"less-{n}", -1)): json.dump(dict(zero=s * mean - 2 * sd, one=s * mean, k=1 / (g * float(v @ v)), mix=m), open(f"{VEC}/{name}.floor.json", "w"))
        print(f"{n}: gain {g:.3f}, projection {mean:.1f} +- {sd:.1f}, one unit of strength moves it by {g * float(v @ v):.1f}", flush=True)


def steer(r):
    """a constant push, or (`hold`) the server's feedback: every token gets what is missing up to the level, at most `most`"""
    if not r.get("u"): return False
    if r.get("hold"): return dict(vector=r["vector"] if r["u"] > 0 else "less-" + r["vector"], level=round(abs(r["u"]), 2), scale=r["most"], start="answer")
    return dict(vector=r["vector"], scale=r["u"], start="answer")


def tell(r):
    for k in range(3):
        try: return post(dict(model="qenano", messages=[dict(role="user", content=r["body"])], max_tokens=220, temperature=.7, top_p=.9, seed=1 + r["seed"], reasoning_effort="low", thinking_budget=1, steering=steer(r))).strip()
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
        F = of(c, "fit")[:5]; R += [rows(d, s, "none") for d in F for s in (0, 1)] + [rows(d, 0, "push", vector=v, layer=int(v.split("_b")[1]), u=u) for v in V if v.startswith(c) for d in F for u in STEPS]
    go(R, "pilot")


def read(stage): return [json.loads(l) for l in open(f"{RES}/{stage}.jsonl")]


def layers():
    R = read("pilot"); B = {(r["id"], r["seed"]): r for r in R if r["method"] == "none"}; O = {}
    for c in CONCEPTS:
        d0 = np.mean([d for (i, s), r in B.items() if r["concept"] == c and s == 1 and (d := damage(r, B[i, 0])) is not None]); best = None
        for v in sorted({r["vector"] for r in R if r["concept"] == c and r["method"] == "push"}):
            Q = {u: [r for r in R if r.get("vector") == v and r["u"] == u] for u in STEPS}; y0 = np.mean([level(r["y"]) for r in B.values() if r["concept"] == c and r["y"] is not None])
            P = {u: dict(y=np.mean([level(r["y"]) for r in q if r["y"] is not None]), damage=np.mean([x for r in q if (x := damage(r, B[r["id"], 0])) is not None] or [9.]), english=np.mean([r["english"] for r in q if r["english"] is not None] or [0])) for u, q in Q.items() if q}; lo, hi = safe(P, d0, -1), safe(P, d0, 1); span = at(P, y0, hi) - at(P, y0, lo); print(c, v, {u: (round(p["y"], 1), round(p["damage"], 2)) for u, p in P.items()}, f"span {span:.1f}", flush=True)
            if best is None or span > best[0]: best = (float(span), v, lo, hi)
        O[c] = dict(vector=best[1], low=best[2], high=best[3], span_on_fit=best[0])
    json.dump(O, open(f"{HERE}/behave/settings_{NAME}.json", "w"), indent=1); print(O)


def most(q): return float(max(-q["low"], q["high"]))


def calibrate():
    S = json.load(open(f"{HERE}/behave/settings_{NAME}.json")); R = []
    for c in CONCEPTS: q = S[c]; R += [rows(d, 0, "none", u=0) for d in of(c, "calibration")[:14]] + [rows(d, 0, "curve", vector=q["vector"], u=x * f) for d in of(c, "calibration")[:14] for x in (q["low"], q["high"]) for f in (.5, 1.)] + [rows(d, 0, "hold curve", vector=q["vector"], u=x, hold=True, most=most(q)) for d in of(c, "calibration")[:14] for x in HOLD]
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
        q = S[c]; P = [r for r in K if r["concept"] == c and r["method"] != "hold curve"]; H = [r for r in K if r["concept"] == c and r["method"] in ("none", "hold curve")]; B = {r["id"]: r for r in P if r["method"] == "none"}; loss = {x: np.mean([d for r in H if r["u"] == x and r["id"] in B and (d := damage(r, B[r["id"]])) is not None]) for x in HOLD}; top = {s: max([abs(x) for x in HOLD if x * s > 0 and loss[x] <= loss[min((v for v in HOLD if v * s > 0), key=abs)] + 1.25]) for s in (-1, 1)}; h = StartCurve([r["u"] for r in H], [level(r["y"]) for r in H], [st[r["id"]] for r in H]); u, y = [r["u"] for r in P], [level(r["y"]) for r in P]; C, D = Curve(u, y), StartCurve(u, y, [st[r["id"]] for r in P]); near = lambda v: round(float(np.clip(v, q["low"], q["high"])), 2); keep = lambda v: round(float(np.clip(v, -top[-1], top[1])), 2); print(c, "levels up to", top, {t: round(h.inverse(t, 4.5)[0], 1) for t in TARGETS}, [round(C.inverse(t)[0], 1) for t in TARGETS], f"reach {C.y.min():.1f} to {C.y.max():.1f}", flush=True)
        for d in of(c, "final")[:16]:
            R += [rows(d, 0, "none")]
            for t in TARGETS:
                W = {"fixed": .6 * (q["high"] if t > 4.5 else q["low"] if t < 4.5 else 0), "curve+start, always open": D.inverse(t, st[d["id"]])[0]}
                R += [rows(d, s, m, target=t, vector=q["vector"], u=near(v), start=st[d["id"]], supported=C.inverse(t)[1]) for m, v in W.items() for s in (0,)] + [rows(d, s, "hold curve+start (feedback)", target=t, vector=q["vector"], u=keep(h.inverse(t, st[d["id"]])[0]), hold=True, most=most(q), start=st[d["id"]], supported=h.inverse(t)[1]) for s in (0,)]
    go(R, "final")


if __name__ == "__main__": globals()[sys.argv[1]]()
