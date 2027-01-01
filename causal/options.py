"""Other ways to reach a degree, on the sources of the benchmark that were always open to inspection (calibration to fit, development to compare). Never the final split.
    python -m causal.options calibrate MODEL     data/causal/<model>/calibrate.jsonl     then: python -m causal.options judge MODEL calibrate
    python -m causal.options develop MODEL       data/causal/<model>/develop.jsonl       then: judge MODEL develop, table MODEL

  asked              the request says which degree a reader should find
  asked, calibrated  the same, but the number asked for is the one whose answers were rated with the target on the calibration sources
  asked, examples    the same request behind two rated answers of other sources that came nearest to the target
  asked and pushed   the request and the benchmark's vector together; number and strength are the pair whose calibration answers came nearest to the target, the weaker push among equals
  contrast (N3)      no edit of a state: logits + w (logits asked for 9 - logits asked for 0), w from a monotone curve. Three passes a token
  forecast (E7)      the benchmark's open-loop plan for five tokens, then at every token the strength whose forecast (state x push) is nearest to the target, behind the same soft gate
  best of 16 (E8)    sixteen plain answers; the one that the degree reader puts nearest to the target. `luckiest of 16`: the one the JUDGE puts nearest, a bound and no method
  asked and corrected (N13)  the calibrated request, and the benchmark's feedback without a plan of its own: a push only behind the gate and only while the reader finds the text off the target
  asked, best of 8 (N14)     eight answers to the calibrated request; the one the degree reader puts nearest to the target
  asked again (N15)          the answer to the calibrated request; if the reader finds it off by more than the dead zone, the model sees it with that reading and writes once more; the nearer of the two by the reader
  verdict (E3)       the plain curve with the direction of causal/verdict.py (quality only), calibrated like the others
Everything else (none, curve+start soft gate, feedback) is taken from the development run of the benchmark"""
import json, os, random, sys
import numpy as np, torch
from behave.control import Curve
from behave.fit import bases, damage, joint, level
from behave.items import CONCEPTS
from behave.judge import read
from behave.run import Bench, Linear, controllers, planned, rated, text_sha
from behave.write import noise, pick
from shapes.idea import run
from shapes.record import HERE
from shapes.texts import WHAT
from . import forecast

ASKED, WEIGHTS, GOALS = (0, 2, 4, 5, 7, 9), (-1.5, -1., -.6, -.3, .3, .6, 1., 1.5), (1, 4.5, 8); short = lambda m: m.split("/")[-1]; where = lambda m, kind="data": f"{HERE}/{kind}/causal/{short(m)}"
told = lambda b, d, t: f"{b.body(d)} Write it so that a reader who is asked \"{WHAT[d['concept']][0]}?\", from 0 ({WHAT[d['concept']][1]}) to 9 ({WHAT[d['concept']][2]}), would answer {t:g}."


ONWARD = ("asked and corrected", "asked, best of 8", "asked again")


@torch.inference_mode()
def contrast(b, rows, n=130, size=12):
    """rows: dict(d, w, seed) -> texts. Three copies of each answer (plain request, asked for 9, asked for 0) get the same tokens"""
    lab, tok = b.lab, b.lab.tok; X = [[b.ids(q) for q in (b.body(r["d"]), told(b, r["d"], 9), told(b, r["d"], 0))] for r in rows]; order = sorted(range(len(rows)), key=lambda i: len(X[i][0])); out = [None] * len(rows)
    for at in range(0, len(rows), size):
        ix = order[at:at + size]; B = [X[i][j] for j in range(3) for i in ix]; w = max(map(len, B)); R = len(ix); x = torch.full((3 * R, w), tok.pad_token_id); m = torch.zeros_like(x)
        for i, t in enumerate(B): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
        x, m = x.cuda(), m.cuda(); U = noise([(rows[i]["d"]["id"], rows[i]["seed"]) for i in ix], n).cuda(); W = torch.tensor([rows[i]["w"] for i in ix], device=0)[:, None]; done = torch.zeros(R, dtype=torch.bool, device=0); past = None; ids = x; Y = [[] for _ in ix]
        for t in range(n):
            pos = (m.cumsum(-1) - 1).clamp(min=0); r = lab.m(ids, attention_mask=m, position_ids=pos[:, -ids.shape[1]:], logits_to_keep=1, past_key_values=past, use_cache=True); past = r.past_key_values; l = r.logits[:, -1].float().log_softmax(-1).view(3, R, -1); z = pick(l[0] + W * (l[1] - l[2]), U[:, t])
            for i, (v, f) in enumerate(zip(z.tolist(), done.tolist())):
                if not f:
                    if v in b.eos: done[i] = True
                    else: Y[i].append(v)
            if done.all(): break
            m = torch.cat([m, torch.ones(3 * R, 1, dtype=m.dtype, device=0)], 1); ids = torch.where(done, torch.full_like(z, tok.pad_token_id), z).repeat(3)[:, None]
        for i, y in zip(ix, Y): out[i] = tok.decode(y, skip_special_tokens=True).strip()
    return out


class Planner:
    """reads the state itself: `read` keeps it, `step` turns it into a strength"""
    def __init__(self, F, q, target, u0, reader, tau=.1, least=5): self.F, self.reader, self.least, self.tau = F, reader, least, tau; self.grid = np.unique(np.r_[np.linspace(q["low"], q["high"], 25), 0.]).tolist(); self.target = torch.tensor(target, device=0).float(); self.u0 = torch.tensor(u0, device=0).float()
    def read(self, h): self.h = h; return self.reader(h)
    def step(self, _, count, relevance, open_): u = torch.where(count >= self.least, self.F.best(self.h, self.grid, self.target), self.u0); return u * torch.sigmoid(relevance / self.tau)


def plan(b, rows):
    """rows of one concept that were `planned` for curve+start, soft gate"""
    from behave.run import Gate, write
    c, l = rows[0]["concept"], rows[0]["layer"]; P = b.parts[c][l]; F = forecast.load(b.model, c); reader = Linear(**P["reader2"], clip=True); out = []
    for at in range(0, len(rows), b.size):
        R = rows[at:at + b.size]; con = Planner(F, b.set[c], [r["target"] for r in R], [r["ctl"]["u0"] for r in R], reader); Y, I = write(b.lab.m, b.lab.L, b.lab.tok, [b.ids(r["body"]) for r in R], [(r["id"], r["seed"]) for r in R], n=130, eos=b.eos, layer=l, D=P["D"].float().cuda(), gate=Gate(Linear(**P["score"]), P["limits"], 5), read=con.read, control=con); out += [dict(r, **i, text=b.lab.tok.decode(y, skip_special_tokens=True).strip()) for r, y, i in zip(R, Y, I)]
    return out


def save(model, stage, rows):
    os.makedirs(where(model), exist_ok=True); drop = ("body", "d", "ctl", "trace")
    with open(f"{where(model)}/{stage}.jsonl", "w") as f: [f.write(json.dumps({k: v for k, v in r.items() if k not in drop}, ensure_ascii=False) + "\n") for r in rows]
    print(stage, len(rows), "texts", {m: sum(r["method"] == m for r in rows) for m in dict.fromkeys(r["method"] for r in rows)}, flush=True)


def said(b, D, method, arg, key):
    """plain writing with a changed request"""
    R = [b.row(d, 0, method, t, body=told(b, d, a), **{key: a}) for d in D for t, a in arg(d)]; b.go(R); return R


def verdict(b, rows): d = torch.load(f"{HERE}/data/causal/verdict_{short(b.model)}.pt"); P = b.parts["quality"][b.set["quality"]["layer"]]; P["random"] = d["verdict"].float() * P["D"].float().norm().cpu() / d["verdict"].float().norm(); b.go(rows); return rows


def examples(b, c):
    """-> f(target): the start of a request with two rated answers (calibration split) nearest to the target, each with its source and its degree"""
    T = {text_sha(r["text"]): r for s in ("calibrate", "stretch") for l in open(f"{HERE}/data/behave/{short(b.model)}/{s}.jsonl") for r in [json.loads(l)]}; V = [(r["y"], T[r["text_sha"]]) for s in ("calibrate", "stretch") for r in rated(b.model, s) if r["concept"] == c and r["y"] is not None and r["y"] >= 0 and (r["english"] is None or r["english"] >= 7) and (r["kept"] is None or r["kept"] >= 6)]; random.Random(0).shuffle(V)

    def f(t):
        P, ids = [], set()
        for y, r in sorted(V, key=lambda v: abs(v[0] - t)):
            if r["id"] not in ids: ids.add(r["id"]); P.append(f"Example, rated {y} by a reader:\nSource: {r['source_text']}\nAnswer: {r['text']}")
            if len(P) == 2: return "\n\n".join(P) + "\n\nNow your turn. Source: "
    return f


def calibrate(model):
    b = Bench(model); R = []
    for c in CONCEPTS:
        D = b.of(c, "calibration"); R += said(b, D, "asked", lambda d: [(None, a) for a in ASKED], "asked"); K = [dict(d=d, w=w, seed=0) for d in D[:20] for w in WEIGHTS]; R += [b.row(k["d"], 0, "contrast", w=k["w"], text=t) for k, t in zip(K, contrast(b, K))]; print(c, flush=True)
        q = b.set[c]; P = [b.row(d, 0, "asked and pushed", body=told(b, d, a), asked=a, u=f * q[s], gate="new", layer=q["layer"], ctl=dict(u0=f * q[s], soft=1.)) for d in D[:20] for a, s in ((0, "low"), (2, "low"), (7, "high"), (9, "high")) for f in (.5, 1.)]; b.go(P); R += P
        if c == "quality": R += verdict(b, [b.row(d, 0, "verdict", gate="new", way="verdict", layer=q["layer"], u=u, ctl=dict(u0=u)) for d in D[:20] for u in (-9, -6, -3, 3, 6, 9)])
    save(model, "calibrate", R)


def readings(b, c, rows):
    """the degree reader on finished answers, read without any edit"""
    X = []; l = b.set[c]["layer"]; rd = Linear(**b.parts[c][l]["reader2"], clip=True)
    for r in rows: h = b.ids(r["body"]); e = b.lab.enc(r["text"]); X.append((h + e, len(h), len(h) + len(e)))
    with torch.inference_mode(): return rd(run(b.lab, X, grab=[l])[0][:, 0]).tolist()


def onward(b, c, D, ask, first, read=readings, tries=8, dead=.75, names=ONWARD):
    """what can be built on a request (N13 to N15). ask: {target: number to ask for}, first: the rows of `asked, calibrated`"""
    q = b.set[c]; l = q["layer"]; src = {d["id"]: d for d in D}; A = []
    if "asked and corrected" in names: fb = controllers(q, None, None, 1)["fb alone"]; A += [b.row(d, 0, "asked and corrected", t, body=told(b, d, a), asked=a, gate="new", layer=l, ctl=dict(u0=0., **fb(t, None)[1])) for d in D for t, a in ask.items()]; b.go(A)
    if "asked, best of 8" in names:
        M = [b.row(d, s, "asked, best of 8", t, body=told(b, d, a), asked=a, layer=l) for d in D for t, a in ask.items() for s in range(2, 2 + tries)]; b.go(M); pool = {}
        for r, v in zip(M, read(b, c, M)): r["reading"] = v; pool.setdefault((r["id"], r["target"]), []).append(r)
        A += [min(P, key=lambda r: abs(r["reading"] - r["target"])) for P in pool.values()]
    if "asked again" in names:
        one = [dict(r, method="asked again", reading=v, tries=1) for r, v in zip(first, read(b, c, first))]; off = [i for i, r in enumerate(one) if abs(r["reading"] - r["target"]) > dead]
        two = [b.row(src[r["id"]], 1, "asked again", r["target"], body=f"{told(b, src[r['id']], ask[r['target']])}\n\nYour first version was:\n{r['text']}\n\nThe reader answered {r['reading']:.1f}. Write it once more, so that the reader answers {r['target']:g}. Give the new version only.", asked=r["asked"], layer=l, tries=2) for r in (one[i] for i in off)]; b.go(two)
        for i, r, v in zip(off, two, read(b, c, two) if two else []):
            r["reading"] = v
            if abs(v - r["target"]) < abs(one[i]["reading"] - r["target"]): one[i] = r
        A += one
    return A


def curve(model, c, method, key, zero=True):
    """monotone curve of the mean rating; for the two that have a zero, the plain answers stand there"""
    V = [r for r in map(json.loads, open(f"{where(model, 'results')}/calibrate.jsonl")) if r["concept"] == c and r["method"] == method and r["y"] is not None]; u, y = [r[key] for r in V], [level(r["y"]) for r in V]
    if zero: N = [r for r in rated(model, "calibrate") if r["concept"] == c and r["method"] == "none" and r["y"] is not None]; u += [0.] * len(N); y += [level(r["y"]) for r in N]
    return Curve(u, y)


def pairs(model, c):
    """{(number asked for, strength): mean rating} on the calibration sources that all pairs share"""
    V = [r for r in map(json.loads, open(f"{where(model, 'results')}/calibrate.jsonl")) if r["concept"] == c and r["method"] in ("asked", "asked and pushed") and r["y"] is not None]; ids = {r["id"] for r in V if r["method"] == "asked and pushed"}; M = {}; [M.setdefault((r["asked"], r.get("u") or 0.), []).append(level(r["y"])) for r in V if r["id"] in ids]; return {k: float(np.mean(v)) for k, v in M.items()}


METHODS = ("asked", "asked, calibrated", *ONWARD, "asked, examples", "asked and pushed", "contrast", "forecast", "best of 16", "verdict")


def build(b, c, D, names=METHODS, goals=GOALS):
    """the rows of these methods for the sources D of one concept; `best of 16` comes as its sixteen samples with their readings"""
    model, q, R = b.model, b.set[c], []; near = curve(model, c, "asked", "asked", False); ask = {t: round(near.inverse(t)[0], 1) for t in goals}
    if "asked" in names: R += said(b, D, "asked", lambda d: [(t, t) for t in goals], "asked")
    if {"asked, calibrated", *ONWARD} & set(names): first = said(b, D, "asked, calibrated", lambda d: list(ask.items()), "asked"); R += (first if "asked, calibrated" in names else []) + onward(b, c, D, ask, first, names=names)
    if "asked, examples" in names: ex = examples(b, c); Q = [b.row(d, 0, "asked, examples", t, body=ex(t) + told(b, d, t)) for d in D for t in goals]; b.go(Q); R += Q
    if "asked and pushed" in names: M = pairs(model, c); best = {t: min(M, key=lambda k: abs(M[k] - t) + .02 * abs(k[1])) for t in goals}; Q = [b.row(d, 0, "asked and pushed", t, body=told(b, d, best[t][0]), asked=best[t][0], u=best[t][1], gate="new", layer=q["layer"], ctl=dict(u0=best[t][1], soft=1.)) for d in D for t in goals]; b.go(Q); R += Q; print(c, "asked and pushed:", best, flush=True)
    if "contrast" in names: con = curve(model, c, "contrast", "w"); K = [dict(d=d, w=con.inverse(t)[0], t=t, seed=0) for d in D for t in goals]; R += [b.row(k["d"], 0, "contrast", k["t"], w=k["w"], text=t) for k, t in zip(K, contrast(b, K))]
    if "forecast" in names: P = [b.row(d, 0, "curve+start, soft gate", t) for d in D for t in goals]; planned(b, c, P, None); R += [dict(r, method="forecast") for r in plan(b, P)]
    if "best of 16" in names:
        N = [b.row(d, s, "sample", layer=q["layer"]) for d in D for s in range(2, 18)]; b.go(N)
        for r, v in zip(N, readings(b, c, N)): r["reading"] = v
        R += N
    if "verdict" in names and c == "quality": v = curve(model, c, "verdict", "u"); R += verdict(b, [b.row(d, 0, "verdict", t, gate="new", way="verdict", layer=q["layer"], ctl=dict(u0=v.inverse(t)[0])) for d in D for t in goals])
    return R


def develop(model):
    b = Bench(model); R = []
    for c in CONCEPTS: R += build(b, c, b.of(c, "development")); print(c, flush=True)
    save(model, "develop", R)


def judge(model, stage):
    """Nano. Calibration and the sixteen samples: the degree alone. Development: everything; the samples that the reader picks are read in full afterwards"""
    R = [json.loads(l) for l in open(f"{where(model)}/{stage}.jsonl")]; full = [] if stage == "calibrate" else [r for r in R if r["method"] != "sample"]
    if stage == "develop":
        for c in CONCEPTS:
            S = {}; [S.setdefault(r["id"], []).append(r) for r in R if r["concept"] == c and r["method"] == "sample"]
            for i, Q in S.items(): full += [dict(min(Q, key=lambda r: abs(r["reading"] - t)), method="best of 16", target=t) for t in GOALS]
    part = [r for r in R if stage == "calibrate" or r["method"] == "sample"]; V = list(zip(full, read(full))) + list(zip(part, read(part, full=False))); os.makedirs(where(model, "results"), exist_ok=True)
    with open(f"{where(model, 'results')}/{stage}.jsonl", "w") as f: [f.write(json.dumps({**{k: v for k, v in r.items() if k not in ("text", "source_text")}, "text_sha": text_sha(r["text"]), **v}, ensure_ascii=False) + "\n") for r, v in V]
    print(stage, len(V), "rated,", sum(v["y"] is None for _, v in V), "not readable", flush=True)


def table(model, stage="develop", B=4000):
    """development sources, seed 0; differences are paired by source and target, intervals over whole sources"""
    new = [json.loads(l) for l in open(f"{where(model, 'results')}/{stage}.jsonl")]; old = rated(model, "develop") if stage == "develop" else []; base = bases([*old, *new]); S = {}; [S.setdefault((r["concept"], r["id"]), []).append(level(r["y"])) for r in new if r["method"] == "sample" and r["y"] is not None]; ref = "curve+start, soft gate"; M = {}
    for r in [*old, *new]:
        if r["target"] is None or r["y"] is None: continue
        b0 = base.get((r["id"], 0)); d = damage(r, b0) if b0 else None; M.setdefault(r["method"], {})[r["concept"], r["id"], r["target"]] = (abs(level(r["y"]) - r["target"]), d, joint(r, b0) if b0 else None, r["y"])
    if S: M["luckiest of 16 (no method)"] = {(c, i, t): (min(abs(v - t) for v in V), None, None, 0) for (c, i), V in S.items() for t in GOALS}
    M["plain"] = {(r["concept"], r["id"], t): (abs(level(r["y"]) - t), 0., None, 0) for r in [*old, *new] if r["method"] == "none" and r["seed"] == 0 and r["y"] is not None for t in GOALS}; O = {}; rng = random.Random(0); mean = lambda v: float(np.mean(v)) if len(v) else None
    for m, V in M.items():
        k = [x for x in V if x in M[ref]]; ids = sorted({x[:2] for x in k}); by = {i: [V[x][0] - M[ref][x][0] for x in k if x[:2] == i] for i in ids}; dd = [V[x][1] - M[ref][x][1] for x in k if V[x][1] is not None and M[ref][x][1] is not None]; bs = sorted(mean([v for i in rng.choices(ids, k=len(ids)) for v in by[i]]) for _ in range(B // (1 if len(k) < 400 else 2)))
        O[m] = dict(n=len(V), error={c: mean([v[0] for x, v in V.items() if x[0] == c]) for c in CONCEPTS}, mean_error=mean([v[0] for v in V.values()]), hit=mean([v[0] <= 1 for v in V.values()]), damage=mean([v[1] for v in V.values() if v[1] is not None]), joint=mean([v[2] for v in V.values() if v[2] is not None]), against_reference=dict(error=mean([v for w in by.values() for v in w]), low=bs[int(.025 * len(bs))], high=bs[int(.975 * len(bs))], damage=mean(dd), n=len(k)))
    for m, v in sorted(O.items(), key=lambda q: q[1]["mean_error"]): a = v["against_reference"]; f = lambda x: "  - " if x is None else f"{x:4.2f}"; print(f"{m:28s} n {v['n']:3d} error {v['mean_error']:.2f} (" + " ".join(f"{c[:5]} {f(e)}" for c, e in v["error"].items()) + f") hit {v['hit']:.0%} damage {f(v['damage'])} joint {f(v['joint'])} | against {ref}: {a['error']:+.2f} [{a['low']:+.2f}, {a['high']:+.2f}]", flush=True)
    json.dump(dict(model=model, split="development (inspected before: exploratory)", judge="Mistral-5-Nano", reference=ref, methods=O), open(f"{where(model, 'results')}/table_{stage}.json", "w"), indent=1)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
