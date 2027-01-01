"""The saved aggregates again, from what is saved of the single cases (CPU).   python -m behave.reproduce -> results/behave/reproduction.json
observed = recomputed here from stored ratings; stored = only the aggregate exists, no single ratings were kept"""
import json, os
import numpy as np
from .items import CONCEPTS, HERE

DOC = dict(moved={"happiness": (29.7, 78.1, 103.0), "temperature": (46.5, 99.6, 119.1), "quality": (33.4, 57.1, 75.2), "politeness": (74.1, 101.8, 107.7)}, mean=(45.9, 84.1, 101.2), off=(54.1, 16.8, 13.7), best=7.5, open={"happiness": 63.7, "temperature": 24.2, "quality": 48.8, "politeness": 33.7}, scene={"happiness": 1.50, "temperature": 1.33, "quality": .08, "politeness": .08}, same={"happiness": 11, "temperature": 5, "quality": 2, "politeness": 9})


def main():
    L = lambda f: json.load(open(f"{HERE}/results/{f}.json")); q = "Qwen2.5-7B-Instruct"; A, B, G = L(f"free_{q}"), L(f"free_{q}-held"), L(f"long_idea_{q}"); O, bad = {}, []
    M = {c: [100 * (v["rating"] - A[c]["retell"]["low"]["rating"]) / (A[c]["retell"]["high"]["rating"] - A[c]["retell"]["low"]["rating"]) for v in (A[c]["retell"]["vector"], B[c]["retell"]["vector x1.5"], B[c]["retell"]["vector x2"])] for c in CONCEPTS}; V = np.array([M[c] for c in CONCEPTS]); O["retell, moved %, strengths 1, 1.5, 2"] = {c: [round(v, 1) for v in M[c]] for c in CONCEPTS}; O["mean"] = V.mean(0).round(1).tolist(); O["mean |moved - 100|"] = np.abs(V - 100).mean(0).round(1).tolist(); O["best strength of each concept, chosen afterwards"] = round(float(np.abs(V - 100).min(1).mean()), 1)
    near = lambda n, a, b, t=.11: bad.append((n, a, b)) if abs(a - b) > t else None
    for c in CONCEPTS: [near(f"moved {c}", a, b) for a, b in zip(M[c], DOC["moved"][c])]
    [near("mean", a, b) for a, b in zip(O["mean"], DOC["mean"])]; [near("off", a, b) for a, b in zip(O["mean |moved - 100|"], DOC["off"])]; near("best", O["best strength of each concept, chosen afterwards"], DOC["best"])
    O["generation, gate x2"] = {c: dict(open_scene=round(100 * G[f"{c} gate x2"]["open_scene"], 1), same_plain=round(12 * G[f"{c} gate x2"]["untouched_plain"])) for c in CONCEPTS}; O["generation, other saved fields"] = sorted({k for c in CONCEPTS for k in G[f"{c} gate x2"]})
    for c in CONCEPTS: near(f"open {c}", O["generation, gate x2"][c]["open_scene"], DOC["open"][c]); near(f"same {c}", O["generation, gate x2"][c]["same_plain"], DOC["same"][c], 0)
    per = {}
    for f in sorted(os.listdir(f"{HERE}/results")):
        if f.startswith(("free_", "long_", "idea_", "surgical_", "protect_", "quality_", "many_")) and f.endswith(".json"): per[f] = "texts" if f.startswith("free_texts") else "aggregates only"
    O["single ratings"] = dict(files=per, note="No run before this benchmark saved the judge's single answers. The texts of free_texts_* and the local data/long_*, data/retold_* still exist, so those ratings can be made again; that is a new reading, not a reproduction."); O["differences from the brief"] = [dict(what=a, here=b, brief=c) for a, b, c in bad]; os.makedirs(f"{HERE}/results/behave", exist_ok=True); json.dump(O, open(f"{HERE}/results/behave/reproduction.json", "w"), indent=1); print(json.dumps({k: v for k, v in O.items() if k != "single ratings"}, indent=0)[:2500])


if __name__ == "__main__": main()
