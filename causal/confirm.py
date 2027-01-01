"""A second final test for what won on development (`options.py`), on sources nobody has touched. Written before any rating of those methods existed.
    python -m causal.confirm make            causal/confirm.json: 44 new sources a concept (rows behind those of the benchmark, same rules, no near copy of an old one), new wordings of the request
    python -m causal.confirm choose MODEL    causal/chosen_<model>.json from the development table, by the RULE; once
    python -m causal.confirm write MODEL     data/causal/<model>/confirm.jsonl, once;   then (Nano): judge MODEL, table MODEL

RULE: the lowest mean error among METHODS that use neither the judge nor the verdict direction (made for one concept only), with at most .25 more damage than `asked, calibrated`; `asked, calibrated` itself may win, then there is nothing to confirm but its lead over the controller.
Compared, paired by source and target, intervals over whole sources: the chosen one minus `asked, calibrated` (primary), minus `fb adjusted, stops`; and `asked, calibrated` minus `fb adjusted, stops`"""
import json, os, re, sys
import numpy as np
from behave import items
from behave.fit import bases, damage, joint, level
from behave.items import CONCEPTS, FROM, HERE, OUT, SETS, TARGETS, sha, shingles
from . import options as o

PLAN, TEXT, EACH, CONTROL, ASK = f"{HERE}/causal/confirm.json", f"{HERE}/data/causal/confirm_sources.json", 44, "fb adjusted, stops", "asked, calibrated"; chosen = lambda m: f"{HERE}/causal/chosen_{o.short(m)}.json"
FAMILY = {"happiness": ("A child asks what happened. Tell it, in three sentences.", "Write the message that the main person sends home that evening, in three sentences."), "temperature": ("Write the first lines of a short film script from this, in three sentences.", "Tell this scene to somebody who was not there, in three sentences."),
          "quality": ("Write what this customer tells a colleague at lunch, in three sentences.", "Shorten this into a note for a travel forum, in three sentences."), "politeness": ("Write this as a letter to the same person, in two or three sentences.", "Leave this as a message on the same person's desk, in two or three sentences.")}


def make():
    if os.path.exists(PLAN): raise SystemExit(f"{PLAN} exists")
    old, M = items.load()[1], json.load(open(items.MANIFEST)); sets = dict(items.SETS); O = dict(items.SETS)
    try:
        for k, (d, c, s, n) in sets.items(): items.SETS[k] = (d, c, s, n + 1500)
        rev = {}; T = items.fetch(rev)
    finally: items.SETS.update(O)
    for k in FROM.values(): assert rev[k]["revision"] == M["sources"][k]["revision"], f"{k}: the public data set has changed"
    used = [shingles(d["text"]) for d in old]; seen = {d["sha"] for d in old}; I = []
    for c in CONCEPTS:
        k = FROM[c]; lo, hi = (80, 330) if c == "politeness" else (130, 340); n = 0
        for i in sorted((i for i, t in enumerate(T[k]) if i >= SETS[k][3] and lo <= len(t) <= hi and "http" not in t and "<url>" not in t and t.count("`") == 0 and (k != "stories" or bool(OUT.search(t)) == (c == "temperature"))), key=lambda i: sha(c + T[k][i])):
            sh = shingles(T[k][i])
            if n == EACH: break
            if sha(T[k][i]) in seen or any(len(sh & u) > .15 * min(len(sh), len(u)) for u in used): continue
            used.append(sh); seen.add(sha(T[k][i])); I.append(dict(id=f"{c[:4]}-{k}-{i}", concept=c, split="confirm", family=f"{c[:4]}-confirm-{n % 2}", source=k, row=i, sha=sha(T[k][i]))); n += 1
        assert n == EACH, (c, n)
    json.dump(dict(rule=re.search(r"RULE: .*", __doc__).group(0), targets=TARGETS, sources=rev, families=FAMILY, items=I), open(PLAN, "w"), indent=1); os.makedirs(os.path.dirname(TEXT), exist_ok=True); json.dump({f"{d['source']}-{d['row']}": T[d["source"]][d["row"]] for d in I}, open(TEXT, "w"), ensure_ascii=False); print(len(I), "new sources")


def sources():
    P, T = json.load(open(PLAN)), json.load(open(TEXT)); I = [dict(d, text=T[f"{d['source']}-{d['row']}"], ask=FAMILY[d["concept"]][int(d["family"][-1])]) for d in P["items"]]; assert all(sha(d["text"]) == d["sha"] for d in I); return I


def pick(table):
    """the RULE, on the methods of a development table"""
    M = {m: v for m, v in table.items() if m in o.METHODS and m != "verdict" and v["damage"] is not None}; top = M[ASK]["damage"] + .25; return min((m for m in M if M[m]["damage"] <= top), key=lambda m: M[m]["mean_error"])


def choose(model):
    if os.path.exists(chosen(model)): raise SystemExit("chosen already")
    T = json.load(open(f"{o.where(model, 'results')}/table_develop.json"))["methods"]; w = pick(T); json.dump(dict(model=model, split="development", chosen=w, table={m: dict(error=v["mean_error"], damage=v["damage"]) for m, v in T.items()}), open(chosen(model), "w"), indent=1); print("chosen:", w)


def write(model):
    if os.path.exists(f"{o.where(model)}/confirm.jsonl"): raise SystemExit("written already: this test is run once")
    w = json.load(open(chosen(model)))["chosen"]; b = o.Bench(model); new = sources(); b.items = [*b.items, *new]; R = []
    for c in CONCEPTS:
        D = b.of(c, "confirm"); Q = [b.row(d, s, "none", layer=b.set[c]["layer"]) for d in D for s in (0, 1)]; b.go(Q); F = o.planned(b, c, [b.row(d, 0, CONTROL, t) for d in D for t in TARGETS], None); b.go(F); B = o.build(b, c, D, tuple(dict.fromkeys((ASK, w))), TARGETS); S = {}; [S.setdefault(r["id"], []).append(r) for r in B if r["method"] == "sample"]
        R += Q + F + [r for r in B if r["method"] != "sample"] + [dict(min(P, key=lambda r: abs(r["reading"] - t)), method="best of 16", target=t) for P in S.values() for t in TARGETS]; print(c, flush=True)
    o.save(model, "confirm", R)


def judge(model): o.judge(model, "confirm")


def paired(M, a, b, key, B=10000):
    """mean difference a - b over shared (concept, source, target), interval over whole sources within concepts"""
    by = {}; [by.setdefault(k[0], {}).setdefault(k[1], []).append(M[a][k][key] - M[b][k][key]) for k in M[a] if k in M[b] and M[a][k][key] is not None and M[b][k][key] is not None]
    if not by: return None
    g = np.random.default_rng(0); V = {c: np.array([np.mean(v) for v in S.values()]) for c, S in by.items()}; d = np.mean([v[g.integers(0, len(v), (B, len(v)))].mean(1) for v in V.values()], 0); return dict(mean=float(np.mean([v.mean() for v in V.values()])), low=float(np.quantile(d, .025)), high=float(np.quantile(d, .975)), sources=sum(map(len, V.values())), by_concept={c: float(v.mean()) for c, v in V.items()})


def table(model):
    R = [json.loads(l) for l in open(f"{o.where(model, 'results')}/confirm.jsonl")]; base = bases(R); M = {}; w = json.load(open(chosen(model)))["chosen"]
    for r in R:
        if r["y"] is None: continue
        if r["target"] is None:
            if r["seed"] == 0: [M.setdefault("nothing done", {}).update({(r["concept"], r["id"], t): (abs(level(r["y"]) - t), None, None)}) for t in TARGETS]
            continue
        b0 = base.get((r["id"], 0)); M.setdefault(r["method"], {})[r["concept"], r["id"], r["target"]] = (abs(level(r["y"]) - r["target"]), damage(r, b0) if b0 else None, joint(r, b0) if b0 else None)
    mean = lambda V, j: (lambda x: float(np.mean(x)) if x else None)([v[j] for v in V.values() if v[j] is not None]); O = dict(model=model, split="confirm (new sources, run once)", judge="Mistral-5-Nano", chosen=w, methods={m: dict(n=len(V), error=mean(V, 0), damage=mean(V, 1), joint=mean(V, 2), by_concept={c: mean({k: v for k, v in V.items() if k[0] == c}, 0) for c in CONCEPTS}) for m, V in M.items()}, contrasts={})
    for m, v in O["methods"].items(): print(f"{m:24s}", {k: round(x, 2) if isinstance(x, float) else x for k, x in v.items() if k != "by_concept"}, {c[:5]: round(x, 2) for c, x in v["by_concept"].items()})
    for a, b in dict.fromkeys(((w, ASK), (w, CONTROL), (ASK, CONTROL))):
        if a == b: continue
        O["contrasts"][f"{a} minus {b}"] = D = {k: paired(M, a, b, j) for j, k in enumerate(("error", "damage", "joint"))}; print(f"{a} minus {b}:", "; ".join(f"{k} {v['mean']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]" for k, v in D.items() if v))
    json.dump(O, open(f"{o.where(model, 'results')}/confirm_table.json", "w"), indent=1)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
