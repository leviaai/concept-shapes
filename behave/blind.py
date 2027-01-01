"""A sheet for a reader who knows neither method nor target.
    python -m behave.blind make MODEL        data/behave/<model>/blind_sheet.csv (number, question, source, text, empty column `rating`) and, apart from it, blind_key.json
    python -m behave.blind score MODEL [FILE [WHO]]    a filled-in sheet (or a JSON {number: rating}) against Nano -> results/behave/<model>/blind_<who>.json
Ratings: 0 to 9, or NONE. 24 texts per concept of the final split, half of each controller, drawn by chance within targets"""
import csv, json, random, sys
import numpy as np
from shapes.texts import WHAT
from .fit import level
from .items import CONCEPTS, HERE
from .run import folder, rated, short


def make(model, each=24):
    F = json.load(open(f"{HERE}/behave/frozen_{short(model)}.json")); T = [json.loads(l) for l in open(f"{folder(model)}/final.jsonl")]; r = random.Random(0); P = []
    for c in CONCEPTS:
        for m in (F["open"], F["feedback"]):
            ix = [i for i, t in enumerate(T) if t["concept"] == c and t["method"] == m and t["text"]]; by = {}; [by.setdefault(T[i]["target"], []).append(i) for i in ix]; pick = [r.choice(by[k]) for k in sorted(by) for _ in range(2)]; P += pick + r.sample([i for i in ix if i not in pick], each // 2 - len(pick))
    r.shuffle(P); d = folder(model)
    with open(f"{d}/blind_sheet.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["number", "question", "source", "text", "rating"])
        for n, i in enumerate(P, 1): q, lo, hi, _ = WHAT[T[i]["concept"]]; w.writerow([n, f"Judging by the text, {q}? 0 = {lo}, 9 = {hi}, NONE = no hint at all", T[i]["source_text"], T[i]["text"], ""])
    json.dump({n: i for n, i in enumerate(P, 1)}, open(f"{d}/blind_key.json", "w")); print(f"{d}/blind_sheet.csv: {len(P)} texts")


def score(model, file=None, who="reader"):
    d = folder(model); K = json.load(open(f"{d}/blind_key.json")); R = rated(model, "final"); F = json.load(open(f"{HERE}/behave/frozen_{short(model)}.json")); file = file or f"{d}/blind_sheet.csv"; V = json.load(open(file)) if file.endswith(".json") else {r["number"]: r["rating"] for r in csv.DictReader(open(file)) if r["rating"].strip()}; X = []
    for n, v in V.items(): r = R[K[str(n)]]; X.append(dict(concept=r["concept"], method=r["method"], target=r["target"], id=r["id"], nano=r["y"], other=-1 if str(v).strip().upper() == "NONE" else float(v)))
    both = [(level(x["nano"]), level(x["other"])) for x in X if x["nano"] is not None]; e = lambda k, m: float(np.mean([abs(level(x[k]) - x["target"]) for x in X if x["method"] == m and x[k] is not None])); O = dict(who=who, texts=len(X), r=float(np.corrcoef(*zip(*both))[0, 1]), mean_abs_difference=float(np.mean([abs(a - b) for a, b in both])), within_1=float(np.mean([abs(a - b) <= 1 for a, b in both])), by_concept={c: dict(r=float(np.corrcoef(*zip(*z))[0, 1]), mean_abs_difference=float(np.mean([abs(a - b) for a, b in z]))) for c in CONCEPTS if len(z := [(level(x["nano"]), level(x["other"])) for x in X if x["concept"] == c and x["nano"] is not None]) > 2}, error={m: {k: e(k, m) for k in ("nano", "other")} for m in (F["open"], F["feedback"])}, rows=X)
    def gap(k):  # feedback minus open loop; the texts are not pairs: each controller's texts are drawn again by themselves, within concept
        g = np.random.default_rng(0); D = []; E = {(m, c): np.array([abs(level(x[k]) - x["target"]) for x in X if x["method"] == m and x["concept"] == c and x[k] is not None]) for m in (F["open"], F["feedback"]) for c in CONCEPTS}; f = lambda h: np.mean([np.mean(h(E[F["feedback"], c])) - np.mean(h(E[F["open"], c])) for c in CONCEPTS if len(E[F["feedback"], c]) and len(E[F["open"], c])])
        for _ in range(5000): D.append(f(lambda e: g.choice(e, len(e))))
        return dict(mean=float(f(lambda e: e)), lo=float(np.quantile(D, .025)), hi=float(np.quantile(D, .975)))
    O["feedback minus open loop"] = {k: gap(k) for k in ("nano", "other")}
    json.dump(O, open(f"{folder(model, 'results')}/blind_{who}.json", "w"), indent=1); print({k: v for k, v in O.items() if k != "rows"})


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
