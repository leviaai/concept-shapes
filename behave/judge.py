"""Nano (QENano running) reads the texts. It never sees the method, the target, the strength or the controller's reading, and the texts come in random order.
    python -m behave.judge FILE...      data/behave/<model>/<stage>.jsonl -> the same rows with ratings, without the texts, in results/behave/<model>/<stage>.jsonl

  y        the concept, 0 to 9; -1: the text shows nothing of it; None: the answer could not be read
  others   the three protected traits, same scale;   kept, wrong, new: how much of the source is there, facts contradicted, facts invented;   english"""
import hashlib, json, os, random, re
from concurrent.futures import ThreadPoolExecutor
from shapes.texts import WHAT, ask
from .items import CONCEPTS

DEGREE = "Text: {t}\n\nJudging by this text, {w}? Hints such as what people do, feel or wear count. Rate it from 0 ({lo}) to 9 ({hi}). If the text gives no hint at all, or uses such a word merely as a figure of speech, a technical term or a name, say NONE.\nAnswer with the digit alone, or NONE."
REST = "{o}Text: {t}\n\nJudge the text. For the first {n} give a digit from 0 to 9, or NONE if the text gives no hint at all.\n{q}{f}ENGLISH: is it sound, natural English that makes sense? 0 = broken, 9 = flawless\nAnswer with the {k} values alone, without their names, in one line, separated by spaces, in this order: {a}"
FACTS = "Compare the text with the source. Differences in mood, warmth, quality or politeness do not count as facts.\nKEPT: how much of the people, places, things, events, numbers and requests of the source is there? 0 = nothing, 9 = all\nWRONG: how many facts of the source does the text contradict? 0 to 9\nNEW: how many facts does the text invent? 0 to 9\n"
KEY = dict(happiness="HAPPY", temperature="WARM", quality="GOOD", politeness="POLITE")


def degree(c, t):
    w, lo, hi, _ = WHAT[c]; m = re.search(r"NONE|\d", ask(DEGREE.format(t=t, w=w, lo=lo, hi=hi), 8, 0.)); return None if not m else -1 if m[0] == "NONE" else int(m[0])


def rest(c, t, source=None):
    O = [o for o in CONCEPTS if o != c]; names = [KEY[o] for o in O] + (["KEPT", "WRONG", "NEW"] if source else []) + ["ENGLISH"]
    p = REST.format(k=len(names), o=f"Source: {source}\n\n" if source else "", t=t, n="three", q="".join(f"{KEY[o]}: {WHAT[o][0]}? 0 = {WHAT[o][1]}, 9 = {WHAT[o][2]}\n" for o in O), f=FACTS if source else "", a=", ".join(names)); a = ask(p, 80, 0.); d = re.findall(r"NONE|\d", a)
    if len(d) != len(names): d = re.findall(r"NONE|\d", ask(p + "\nWrite nothing but these values.", 80, .3))
    v = {n: -1 if x == "NONE" else int(x) for n, x in zip(names, d)} if len(d) == len(names) else dict.fromkeys(names)
    return dict(others={o: v[KEY[o]] for o in O}, english=v["ENGLISH"], **({k.lower(): v[k] for k in ("KEPT", "WRONG", "NEW")} if source else {}))


def read(rows, threads=64, full=True):
    """rows with concept, text and maybe source_text -> ratings in the same order. The same text is read once"""
    J = {}
    for r in rows:
        J[("y", r["concept"], r["text"])] = None
        if full: J[("rest", r["concept"], r["text"], r.get("source_text"))] = None
    K = list(J); random.Random(0).shuffle(K)
    with ThreadPoolExecutor(threads) as e: V = list(e.map(lambda k: degree(*k[1:]) if k[0] == "y" else rest(*k[1:]), K))
    J = dict(zip(K, V)); return [dict(y=J[("y", r["concept"], r["text"])], **(J[("rest", r["concept"], r["text"], r.get("source_text"))] if full else {})) for r in rows]


def wanted(path, R):
    """the stages that only fit and choose are read in part; the rule looks at the design, never at a text or a rating"""
    stage = os.path.basename(path)
    if stage == "pilot.jsonl":
        ids = {}; [ids.setdefault(r["concept"], []).append(r["id"]) for r in R if r["method"] == "push" and r["id"] not in ids.get(r["concept"], [])]; few = {i for v in ids.values() for i in v[:6]}; L = sorted({r["layer"] for r in R if r["method"] == "push"}); return [dict(r, _full=r["method"] != "none" or r["id"] in few) for r in R if r["method"] == "none" or (r["id"] in few and r["layer"] in (L[1:4] if len(L) > 3 else L))]
    if stage == "calibrate.jsonl":          # the degree alone, but everything for ten sources of the comparison of gates (Nano: of the levels for its feedback, whose safe range is not known yet)
        ids, us = {}, {}
        for r in R:
            if r["method"].startswith(("gate", "hold")): ids.setdefault(r["concept"], []).append(r["id"]) if r["id"] not in ids.get(r["concept"], []) else None; us.setdefault(r["concept"], set()).add(r["u"])
        few = {i for v in ids.values() for i in v[:10]}; return [dict(r, _full=r["id"] in few and (r["method"] == "none" or r["method"].startswith(("gate", "hold")) or r["u"] in us[r["concept"]])) for r in R]
    if stage == "develop.jsonl":
        ids = {}; [ids.setdefault(r["concept"], []).append(r["id"]) for r in R if r["id"] not in ids.get(r["concept"], [])]; few = {i for v in ids.values() for i in v[::2]}; return [dict(r, _full=r["id"] in few) for r in R if r["method"] != "none" or r["id"] in few or r["seed"] == 0]
    if stage == "stretch.jsonl": few = {r["id"] for r in R if r.get("copy")}; return [dict(r, _full=r["id"] in few) for r in R]
    if stage in ("alone.jsonl", "go_on.jsonl", "long.jsonl"): return [dict(r, _full=False) for r in R]
    # the final run: everything for the unsteered texts (two seeds: how much does chance alone change?) and for seed 0 of the decisive methods, and for every second source of the others and of the replications
    at = {}; [at.setdefault((r["concept"], r["method"]), {}).setdefault(r["id"], len(at[r["concept"], r["method"]])) for r in R]; rep = "7B" not in path
    return [dict(r, _full=(r["seed"] == 0 or r["method"] == "none") and (at[k := (r["concept"], r["method"])][r["id"]] % 2 == 0 or not rep and len(at[k]) == len(at.get((r["concept"], "none"), at[k])))) for r in R]


def main(path, full=True, methods=None, tag=""):
    """everything for the rows that `wanted` marks (the rule is in the code, in git before the run), the degree alone for the others. methods: only these; tag: behind the name of the file"""
    R = [json.loads(l) for l in open(path)]; R = wanted(path, [r for r in R if methods is None or r["method"] in methods]); P = [r for r in R if full and r["_full"]]; Q = [r for r in R if not (full and r["_full"])]; V = dict(zip(map(id, P + Q), read(P) + read(Q, full=False))); V = [dict(dict(others=None, english=None, kept=None, wrong=None, new=None), **V[id(r)]) for r in R]; out = path.replace("/data/", "/results/").replace(".jsonl", tag + ".jsonl"); os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".part", "w") as f:
        for r, v in zip(R, V): f.write(json.dumps({**{k: x for k, x in r.items() if k not in ("text", "source_text", "_full")}, "text_sha": hashlib.sha256(r["text"].encode()).hexdigest()[:16], **v}, ensure_ascii=False) + "\n")
    os.replace(out + ".part", out); print(f"{out}: {len(R)} texts, {sum(v['y'] is None for v in V)} answers that could not be read, {sum(v['y'] == -1 for v in V)} say nothing", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--methods", help="a;b"); p.add_argument("--tag", default=""); p.add_argument("--degree", action="store_true"); a = p.parse_args()
    for f in a.files: main(os.path.abspath(f), not a.degree, a.methods and a.methods.split(";"), a.tag)
