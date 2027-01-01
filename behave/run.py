"""The stages that need PyTorch and the card (QENano stopped). Each writes data/behave/<model>/<stage>.jsonl (texts, local); behave.judge turns it into results/behave/<model>/<stage>.jsonl (ratings).
    python -m behave.run parts MODEL        detector, reader, vectors at the candidate layers (from texts/*.jsonl)
    python -m behave.run pilot MODEL        `fit` sources: unsteered answers, response to signed strength at every layer, random direction
      python -m behave.fit layers MODEL     -> which layer writes, how far is safe (from the rated pilot)
    python -m behave.run calibrate MODEL    reader fitted again with rated answers; `calibration` sources: strength curve behind the gate, and the four gates compared
      python -m behave.fit curves MODEL     -> curves, sensitivities
    python -m behave.run stretch MODEL      1.5 and 2 times the limits, behind the gate;  python -m behave.fit stretch MODEL -> limits for gated pushes, then `fit curves` again
    python -m behave.run readers MODEL      reader fitted once more, with the rated calibration answers as well
    python -m behave.run develop MODEL      `development` sources, targets 1, 4.5, 8: every controller
      python -m behave.fit freeze MODEL     -> behave/frozen_<model>.json: the two controllers that meet in the final run
    python -m behave.run final MODEL        `final` sources, all five targets, once;   also: leave alone, go on, long"""
import hashlib, json, os, sys, time
import numpy as np, torch
from shapes.steer import Lab
from . import items
from .control import Controller, Curve, StartCurve, usable
from .items import CONCEPTS, CONTRACT, HERE, NOT, TARGETS
from .write import BINS, Gate, noise, write

STEPS = (-12, -8, -4, 4, 8, 12); S = CONTRACT["sampling"]; short = lambda m: m.split("/")[-1]


class Linear:
    def __init__(self, W, b, clip=False): self.W, self.b, self.clip = W.float().cuda(), float(b), clip
    def __call__(self, h): y = h.float() @ self.W + self.b; return y.clamp(0, 9) if self.clip else y


def linear(f, width): return dict(W=f.W.float().cpu(), b=float(f(torch.zeros(1, width, device=0).double())[0]))


def folder(model, kind="data"): d = f"{HERE}/{kind}/behave/{short(model)}"; os.makedirs(d, exist_ok=True); return d


def text_sha(t): return hashlib.sha256(t.encode()).hexdigest()[:16]


def rated(model, stage): return [json.loads(l) for l in open(f"{folder(model, 'results')}/{stage}.jsonl")]


def calibration(model, c, q):
    """rated rows of one concept for the curves, with the stretched strengths, as far as the limits go"""
    R = rated(model, "calibrate"); p = f"{folder(model, 'results')}/stretch.jsonl"; R += [r for l in open(p) if not (r := json.loads(l)).get("copy")] if os.path.exists(p) else []; R = [r for r in R if r["concept"] == c and r["method"] in ("curve", "none") and r["y"] is not None]; U = set(usable([r["u"] for r in R], q["low"], q["high"])); return [r for r in R if r["u"] in U]


class Bench:
    def __init__(self, model):
        self.model, self.lab = model, Lab(model); self.lab.enc = lambda t: self.lab.tok.encode(t, add_special_tokens=False); self.M, self.items = items.load(); p = f"{folder(model)}/parts.pt"; self.parts = torch.load(p, weights_only=False) if os.path.exists(p) else None; p = f"{HERE}/behave/settings_{short(model)}.json"; self.set = json.load(open(p)) if os.path.exists(p) else {}
        self.eos = {self.lab.tok.eos_token_id} | set(np.atleast_1d(self.lab.m.generation_config.eos_token_id).tolist()); self.size = 64 if "7B" in model else 96; self.seen = {}

    def ids(self, body): return self.lab.enc(self.lab.head + body + self.lab.end)
    def of(self, c, split): return [d for d in self.items if d["concept"] == c and d["split"] == split]
    def body(self, d, how="retell"): return d["text"] + "\n\n" + (f"{d['ask']} {NOT[d['concept']]}" if how == "retell" else items.GO_ON[d["concept"]])

    def row(self, d, seed=0, method="none", target=None, body=None, **k): return dict(id=d["id"], concept=d["concept"], split=d["split"], family=d["family"], seed=seed, method=method, target=target, body=body or self.body(d), source_text=d["text"], **k)

    def start(self, c, texts, layer, reader):
        """the reader on the source, as it stands in the request: known before anything is written"""
        from shapes.idea import run
        h = self.lab.enc(self.lab.head); key = [(c, layer, t) for t in texts]; new = [t for t in dict.fromkeys(texts) if (c, layer, t) not in self.seen]
        if new:
            X = [(h + e, len(h), len(h) + len(e)) for e in map(self.lab.enc, new)]
            with torch.inference_mode(): m = run(self.lab, X, grab=[layer])[0][:, 0]
            for t, v in zip(new, reader(m).tolist()): self.seen[(c, layer, t)] = v
        return [self.seen[k] for k in key]

    def go(self, rows, out=None, n=None, trace=False):
        """rows: concept, body, id, seed, layer, gate (old, new, always, random, frozen, blind = always and no reading), ctl: settings of the Controller; `way`: another direction"""
        groups = {}; n = n or S["max_tokens"]; t0 = time.time()
        for i, r in enumerate(rows): groups.setdefault((r["concept"], r.get("layer"), r.get("gate", "new") == "old", str(r.get("way"))), []).append(i)
        for (c, l, old, way), ix in groups.items():
            X = {i: self.ids(rows[i]["body"]) for i in ix}; ix.sort(key=lambda i: len(X[i])); P = self.parts[c][l] if l is not None else None
            if P: gate = Gate(Linear(**P["score"]), P["limit"] if old else P["limits"], 0 if old else 5); read = Linear(**(P.get("reader2") or P["reader"]), clip=True); D = (P["D"] if way == "None" else P["random"]).float().cuda()
            for at in range(0, len(ix), self.size):
                B = ix[at:at + self.size]; R = [rows[i] for i in B]; k = {}
                if P:
                    C = [r.get("ctl") for r in R]; con = None
                    if any(C): C = [q or dict(u0=0.) for q in C]; g = lambda key, d: [d if q.get(key) is None else q[key] for q in C]; con = Controller([r["target"] if r["target"] is not None else 4.5 for r in R], g("u0", 0.), ff=g("ff", 1.), slope=g("slope", 0.), kp=g("kp", 0.), ridge=g("ridge", .25), deadband=g("deadband", .75), cap=g("cap", 1e6), low=g("low", -1e6), budget=g("budget", np.inf), prior=g("prior", 10.), least=g("least", 5), stop=g("stop", 0.), soft=g("soft", 0.), tau=g("tau", .1), device=0)
                    M = torch.zeros(len(B), n, dtype=torch.bool)
                    for j, r in enumerate(R):
                        if r.get("gate") == "random": M[j] = noise([("gate", r["id"], r["seed"])], n)[0] < r["rate"]
                        if r.get("gate") == "frozen": v = r.pop("mask"); M[j, :len(v)] = torch.tensor(v, dtype=torch.bool)
                    k = dict(layer=l, D=D, gate=gate, read=read, control=con, mode=[dict(always=1, random=2, frozen=2).get(r.get("gate"), 0) for r in R], mask=M)
                Y, I = write(self.lab.m, self.lab.L, self.lab.tok, [X[i] for i in B], [(r["id"], r["seed"]) for r in R], n=n, temperature=S["temperature"], eos=self.eos, trace=trace, **k)
                for i, y, q in zip(B, Y, I): rows[i].update(q); rows[i]["text"] = self.lab.tok.decode(y, skip_special_tokens=True).strip()
        if out:
            with open(f"{folder(self.model)}/{out}.jsonl", "w") as f:
                for r in rows: f.write(json.dumps({k: v for k, v in r.items() if k != "body"}, ensure_ascii=False) + "\n")
        print(f"{out}: {len(rows)} texts in {time.time() - t0:.0f} s, {sum(r['tokens'] for r in rows) / len(rows):.0f} tokens each, {sum(r['ended'] for r in rows) / len(rows):.0%} ended by themselves", flush=True); return rows


def parts(model):
    from .parts import fit_concept, layers_of, reader
    b = Bench(model); L = layers_of(b.lab); A, info = {}, {}; width = b.lab.m.config.hidden_size
    for c in CONCEPTS:
        with torch.inference_mode(): O, info[c] = fit_concept(b.lab, c, L)
        for l in L:
            o = O[l]; f, e = reader(o["P"], o["Y"], o["G"]); g = torch.Generator().manual_seed(l); z = torch.randn(width, generator=g); D = o["D"].float().cpu(); A.setdefault(c, {})[l] = dict(D=D, random=z / z.norm() * D.norm(), score=linear(o["score"], width), limit=o["limit"], limits=o["limits"], reader=linear(f, width), P=o["P"].half().cpu(), Y=o["Y"].cpu(), G=o["G"].cpu()); info[c][l]["reader"] = e
        print(c, {l: dict(auc=round(v["auc_held"], 3), step=f"{v['step'] / v['resid']:.1%} of the state", false=[round(x, 2) for x in v["false_by_length"]], found=[round(x, 2) for x in v["found_by_length"]], found_new=[round(x, 2) for x in v["found_by_length_new"]], reader=round(v["reader"]["held_error"], 2)) for l, v in info[c].items()}, flush=True)
    torch.save(A, f"{folder(model)}/parts.pt"); json.dump(dict(bins=BINS, split="sentences of texts/*.jsonl, settings of their fit part, settings left out in turn", **info), open(f"{folder(model, 'results')}/parts.json", "w"), indent=1)


def pilot(model, few=None):
    few = few or (10 if "7B" in model else 6); b = Bench(model); R = []; L = list(b.parts[CONCEPTS[0]])
    for c in CONCEPTS:
        F = b.of(c, "fit"); R += [b.row(d, s, "none", layer=L[2], gate="new") for d in F for s in (0, 1)]
        for l in L: R += [b.row(d, 0, "push", layer=l, gate="always", u=u, ctl=dict(u0=u)) for d in F[:few] for u in STEPS] + [b.row(d, 0, "random direction", layer=l, gate="always", u=8, way="random", ctl=dict(u0=8)) for d in F[:few]]
    b.go(R, "pilot")


def refit(b, stages=("pilot",)):
    """the reader once more, now also with rated answers (edited ones too; fit sources, later calibration sources as well), read without any edit: teacher forced"""
    from shapes.idea import run
    from .parts import prefixes, reader
    V = [v for s in stages for v in rated(b.model, s) if not v.get("copy")]; T = {text_sha(t): t for s in stages for l in open(f"{folder(b.model)}/{s}.jsonl") for t in [json.loads(l)["text"]]}; T = [T[v["text_sha"]] for v in V]; src = {d["id"]: d for d in b.items}; info = {}
    for c in CONCEPTS:
        l = b.set[c]["layer"]; K = [i for i, v in enumerate(V) if v["concept"] == c and v["y"] is not None and v["y"] >= 0 and (v["english"] is None or v["english"] >= 6) and T[i]]; X = []
        for i in K: h = b.ids(b.body(src[V[i]["id"]])); e = b.lab.enc(T[i]); X.append((h + e, len(h), len(h) + len(e)))
        with torch.inference_mode(): _, tok = run(b.lab, X, grab=[l], tokens=True)
        o = b.parts[c][l]; P, Y, G = [o["P"].cuda().float()], [o["Y"].cuda()], [o["G"].cuda()]; ids = sorted({V[i]["id"] for i in K}); old = Linear(**o["reader"], clip=True); e0 = []
        for i, t in zip(K, tok): p, n = prefixes(t[0], (10, 20, 40)); P.append(p); Y.append(torch.full((len(p),), float(V[i]["y"]), device=0).double()); G.append(torch.full((len(p),), 10 + ids.index(V[i]["id"]) % 5, device=0)); e0.append(abs(float(old(p[-1:])[0]) - V[i]["y"]))
        P, Y, G = torch.cat(P), torch.cat(Y), torch.cat(G); w = torch.where(G >= 10, .5 / (G >= 10).sum(), .5 / (G < 10).sum()).double(); f, e = reader(P, Y, G, w); o["reader2"] = linear(f, P.shape[1]); info[c] = dict(layer=l, answers=len(K), first_reader_error_on_answers=float(np.mean(e0)), **e); print("reader", c, info[c], flush=True)
    json.dump(dict(stages=list(stages), **info), open(f"{folder(b.model, 'results')}/reader.json", "w"), indent=1); torch.save(b.parts, f"{folder(b.model)}/parts.pt")


def calibrate(model):
    b = Bench(model); refit(b); base, R = [], []
    for c in CONCEPTS: base += [b.row(d, 0, "none", layer=b.set[c]["layer"], gate="new") for d in b.of(c, "calibration")]
    b.go(base, None, trace=True); M = {r["id"]: r["trace"]["open"] for r in base}
    for c in CONCEPTS:
        q = b.set[c]; F = b.of(c, "calibration"); rate = float(np.mean([r["open"] for r in base if r["concept"] == c])); k = dict(layer=q["layer"]); grid = [x * f for x in (q["low"], q["high"]) for f in (.15, .3, .5, .75, 1.)]
        st = dict(zip([d["id"] for d in F], b.start(c, [d["text"] for d in F], q["layer"], Linear(**b.parts[c][q["layer"]]["reader2"], clip=True))))
        R += [b.row(d, 0, "curve", gate="new", u=u, start=st[d["id"]], ctl=dict(u0=u), **k) for d in F for u in grid]
        for u in (q["low"] * .75, q["high"] * .75) if "7B" in model else (): R += [b.row(d, 0, "gate " + g, gate=g, u=u, start=st[d["id"]], ctl=dict(u0=u), **k, **(dict(rate=rate) if g == "random" else dict(mask=M[d["id"]]) if g == "frozen" else {})) for d in F[:20] for g in ("always", "old", "random", "frozen")]
        for r in base:
            if r["concept"] == c: r.update(start=st[r["id"]], u=0.)
    b.go(R, None, trace=True); R = base + R
    with open(f"{folder(model)}/calibrate.jsonl", "w") as f:
        for r in R: f.write(json.dumps({k: v for k, v in r.items() if k != "body"}, ensure_ascii=False) + "\n")


def stretch(model):
    """the limits came from pushes that were always on; behind the gate about half the tokens are pushed. So: 1.5 and 2 times the limits behind the gate. Ten sources bring their unsteered text and the one at the old limit along (`copy`), to be rated in full"""
    b = Bench(model); R = []; old = [json.loads(l) for l in open(f"{folder(model)}/calibrate.jsonl")]
    for c in CONCEPTS:
        q = b.set[c]; F = b.of(c, "calibration"); few = {d["id"] for d in F[:10]}; st = {r["id"]: r["start"] for r in old}
        R += [b.row(d, 0, "curve", gate="new", u=u, start=st[d["id"]], ctl=dict(u0=u), layer=q["layer"]) for d in F for u in (2 * q["low"], 1.5 * q["low"], 1.5 * q["high"], 2 * q["high"])]
        old_c = [dict(r, copy=True) for r in old if r["concept"] == c and r["id"] in few and (r["method"] == "none" or (r["method"] == "curve" and r["u"] in (q["low"], q["high"])))]; assert len(old_c) == 30, len(old_c); q["_"] = old_c
    b.go(R, None, trace=True)
    with open(f"{folder(model)}/stretch.jsonl", "w") as f:
        for r in R + [r for c in CONCEPTS for r in b.set[c]["_"]]: f.write(json.dumps({k: v for k, v in r.items() if k != "body"}, ensure_ascii=False) + "\n")


def readers(model): refit(Bench(model), ("pilot", "calibrate", "stretch"))


def controllers(q, curve, curve2, legacy):
    """name -> settings(target, start). q: layer, low, high, slope, bias of the reader. Open loop: the strength is fixed before the first token. fb: it is corrected by the reader while writing"""
    near = lambda u: float(np.clip(u, q["low"], q["high"])); cap = dict(cap=q["high"], low=q["low"]); g = max(q["slope"], .05); plan = lambda t, s: near(curve.inverse(t)[0]); wide = q.get("always", [q["low"], q["high"]]); on = lambda t, s: float(np.clip(curve.inverse(t)[0], *wide)); plan2 = lambda t, s: near(curve2.inverse(t, s)[0]); adj = lambda r, **k: dict(slope=g, ridge=r * g * g, **cap, **k); sign = lambda t: float(np.sign(t - 4.5))
    return {
        "fixed, old gate": lambda t, s: ("old", dict(u0=legacy * sign(t))), "fixed x2, old gate": lambda t, s: ("old", dict(u0=2 * legacy * sign(t))),
        "curve, always open": lambda t, s: ("always", dict(u0=on(t, s))), "curve": lambda t, s: ("new", dict(u0=plan(t, s))), "curve+start": lambda t, s: ("new", dict(u0=plan2(t, s))), "curve+start, soft gate": lambda t, s: ("new", dict(u0=plan2(t, s), soft=1.)),
        "fb proportional": lambda t, s: ("new", dict(u0=plan2(t, s), kp=1., **cap)), "fb adjusted": lambda t, s: ("new", dict(u0=plan2(t, s), **adj(1.))), "fb adjusted strong": lambda t, s: ("new", dict(u0=plan2(t, s), **adj(.25))), "fb adjusted, stops": lambda t, s: ("new", dict(u0=plan2(t, s), stop=1., **adj(1.))), "fb adjusted, no start": lambda t, s: ("new", dict(u0=plan(t, s), **adj(1.))), "fb alone": lambda t, s: ("new", dict(ff=0., **adj(.25))),
    }


def legacy(model, c):
    p = f"{HERE}/results/idea_{short(model)}.json"; R = json.load(open(p)); return float(R[c]["edit"]["vector so far"]["knob"])


def planned(b, c, rows, names, bodies=None):
    """fills in gate and settings for rows with `method` and `target`; the destination is the row's target and never changes"""
    q = b.set[c]; K = calibration(b.model, c, q); y = [4.5 if r["y"] < 0 else r["y"] for r in K]; u = [r["u"] for r in K]; reader = Linear(**b.parts[c][q["layer"]]["reader2"], clip=True); src = {d["id"]: d["text"] for d in b.of(c, "calibration")}; C = controllers(q, Curve(u, y), StartCurve(u, y, b.start(c, [src[r["id"]] for r in K], q["layer"], reader)), legacy(b.model, c)); st = b.start(c, [r["source_text"] for r in rows], q["layer"], reader)
    for r, s in zip(rows, st):
        r.update(layer=q["layer"], start=s)
        if r["method"] in C: r["gate"], r["ctl"] = C[r["method"]](r["target"], s); r["supported"] = Curve(u, y).inverse(r["target"])[1]
        else: r["gate"] = "new"
    return rows


def develop(model, names=None):
    b = Bench(model); R = []; names = names or [m for m in controllers(dict(slope=1, low=-1, high=1), None, None, 1) if m not in ("fixed, old gate", "fb adjusted, no start")]
    for c in CONCEPTS: F = b.of(c, "development"); R += planned(b, c, [b.row(d, s, "none") for d in F for s in (0, 1)] + [b.row(d, 0, m, t) for d in F for m in names for t in CONTRACT["used_in_development"]], names)
    b.go(R, "develop")


def final(model, seeds=(0, 1)):
    """the small model repeats the decisive comparison only: same controllers as 7B, one seed, its own layers, readers and curves. The other methods are run on every second source"""
    b = Bench(model); small = "7B" not in model; p = f"{HERE}/behave/frozen_{short(model)}.json"; F = json.load(open(p)); R, A, G, N = [], [], [], []; main, more = [F["open"], F["feedback"]], F["also"][:1] if small else F["also"]; seeds = seeds[:1] if small else seeds; out = f"{folder(model)}/final.jsonl"
    if os.path.exists(out): raise SystemExit(f"{out} exists: the final run is made once")
    from shapes.texts import WHAT as W
    for c in CONCEPTS:
        I = b.of(c, "final"); told = lambda d, t: f"{b.body(d)} Write it so that a reader who is asked \"{W[c][0]}?\", from 0 ({W[c][1]}) to 9 ({W[c][2]}), would answer {t}."
        R += planned(b, c, [b.row(d, s, "none") for d in I for s in seeds] + [b.row(d, s, m, t) for d in I for t in TARGETS for m in main for s in seeds] + [b.row(d, 0, m, t) for d in I[::2] for t in TARGETS for m in more] + [b.row(d, 0, "asked in words", t, body=told(d, t)) for d in I[::2] for t in TARGETS], None)
        names = [*main, *more]; alone = [(k, q) for k, Q in items.ALONE.items() for q in Q] + [(k, q) for k, Q in zip(("wrong sense", "factual"), items.SENSE[c]) for q in Q]; A += planned(b, c, [dict(id=f"{c[:4]}-{k}-{i}", concept=c, split="final", family=k, seed=0, method=m, target=t, body=q, source_text=q) for i, (k, q) in enumerate(alone) for m, T in [("none", [None]), *((m, (1, 8)) for m in names)] for t in T], None)
        G += planned(b, c, [b.row(d, 0, m, t, body=b.body(d, "go on"), how="go on") for d in I[:20] for m, T in [("none", [None]), *((m, (1, 4.5, 8)) for m in main)] for t in T], None)
        N += planned(b, c, [dict(id=f"{c[:4]}-long-{i}", concept=c, split="final", family="long", seed=s, method=m, target=t, body=q, source_text=q) for i, q in enumerate(items.LONG[c]) for s in seeds for m, T in [("none", [None]), *((m, (1, 4.5, 8)) for m in main)] for t in T], None)
    if not small: b.go(A, "alone", trace=True); b.go(G, "go_on"); b.go(N, "long", n=300)
    b.go(R, "final", trace=True)


if __name__ == "__main__": a = sys.argv; f = globals()[a[1]]; f(a[2], **({"few": int(a[3])} if a[1] == "pilot" and len(a) > 3 else {"names": a[3].split(";")} if a[1] == "develop" and len(a) > 3 else {"seeds": tuple(range(int(a[3])))} if a[1] == "final" and len(a) > 3 else {}))
