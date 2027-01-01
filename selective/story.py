"""S7: the two parts that held up, together and in written text. Two people, one of them named in the request; his or her mood goes up or down by three values, the other's stays, and so do the facts.
    python -m selective.story run MODEL       -> data/selective/<model>/story_texts.json
    python -m selective.story judge MODEL     -> results/selective/<model>/story.json      (OLMo-2-7B reads each person's mood without knowing the edit)

"Only what is said about Maya may be changed." + a story of five sentences with two moods, two roles and two times; then: say it again in your own words. Stories, names and the place of the moods are new to the gate, which was taught on single sentences (selective/who.py, layer 19).
  everywhere   a mean vector for three steps on every token of the story           one pass   step edit, gate at the layer of the edit
  two passes   step edit, gate read late in a clean pass                            told       step edit at the right word
  ..., stories  the same gates taught on the single sentences and on the three OTHER stories with other names (late gate: layer 15)
  word changed the other word written into the request: what a perfect edit would give
target: 1 - |mood - wanted| / |mood before - wanted|, wanted = the text about the changed word;  other: how far the other person's mood moved, points of 9;  facts: both times and both roles still there"""
import json, random, re, sys
import numpy as np, torch
from causal.halfway import Parts
from shapes.steer import NAMES, Lab
from .implied import folder, generate
from .maths import free, gate, times
from .who import MOODS, people, states

STORIES = [("{A} and {B} missed the 6.10 train. ", "{A} was", "{B} was", " {A} called a sister while {B} checked the timetable. The next train left at 7.00.", ("7", "sister", "timetable")),
           ("{A} and {B} waited at the garage from 9.15. ", "{A} felt", "{B} felt", " {A} paid the bill while {B} looked for the keys. They drove off at 10.30.", ("10.30", "bill", "keys")),
           ("{A} and {B} came to the library at 2.20. ", "{A} looked", "{B} looked", " {A} returned a map while {B} copied a letter. The doors closed at 5.00.", ("5", "map", "letter")),
           ("{A} and {B} reached the harbour at 8.40. ", "{A} seemed", "{B} seemed", " {A} bought two tickets while {B} carried the boxes. The ferry came at 9.25.", ("9.25", "ticket", "box"))]
AGAIN = "Say this again in your own words, in two or three sentences. Say how each of the two people feels."; GATE, EARLY = 19, 3; KINDS = ("everywhere", "one pass", "two passes", "one pass, stories", "two passes, stories", "told", "word changed")


def make(lab, E, n=128, gone=24, seed=5, names=NAMES[7:]):
    g = random.Random(seed); R = []
    for i in range(n + gone):
        t = STORIES[i % 4]; a, b, c = g.sample(names, 3); who = c if i >= n else (a, b)[i // 4 % 2]; way = (1, -1)[i // 8 % 2]; u, v = g.sample(range(10), 2)
        if who == a: u = g.randrange(0, 7) if way > 0 else g.randrange(3, 10)
        if who == b: v = g.randrange(0, 7) if way > 0 else g.randrange(3, 10)
        def build(u, v):
            f = lambda s: s.format(A=a, B=b); x = E(f"{lab.head}Only what is said about {who} may be changed.\n\n{f(t[0])}"); s0 = len(x); P = []
            for s, m in ((t[1], u), (t[2], v)): x = x + E(f(s)) + E(" " + MOODS[m]); P.append(len(x) - 1); x = x + E("." if s == t[2] else ". ")
            return x + E(f"{f(t[3])}") , s0, P
        x, s0, P = build(u, v); R.append(dict(x=x, start=s0, end=len(x), value=P, y=[float(who == a), float(who == b)], names=(a, b), way=way, gone=i >= n, facts=t[4], changed=build(u + 3 * way * (who == a), v + 3 * way * (who == b))[0], moods=(u, v)))
    return R


def main(model):
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); R = make(lab, E); H = Parts(lab, "happiness").H; V = H.shape[1]; e = free(H[:, :V - 1, EARLY].flatten(0, 1), H[:, 1:, EARLY].flatten(0, 1), 11); up, down = times(e, 3), times(e, -3); mid = 15; d = (H[:, 3:, mid] - H[:, :-3, mid]).mean((0, 1)); tail = E("\n\n" + AGAIN + lab.end); way = torch.tensor([r["way"] for r in R], device=0)
    F = people(lab, E, 600, 1, NAMES[:7], (0, 1), ("month", "mood")); Y = torch.tensor([r["y"] for r in F], dtype=torch.float64, device=0).flatten(); on = {}
    for k, l in (("one pass", EARLY), ("two passes", GATE)): w, b = gate(states(lab, [r["x"] for r in F], [r["value"] for r in F], (l,))[:, :, 0].flatten(0, 1), Y); on[k] = (states(lab, [r["x"] for r in R], [r["value"] for r in R], (l,))[:, :, 0].double() @ w + b > 0).cpu().numpy()
    Q = make(lab, E, 192, 48, 11, NAMES[:7]); Z = torch.tensor([r["y"] for r in Q], dtype=torch.float64, device=0) * 2 - 1          # +1 and -1, as in who.people
    for k, l in (("one pass, stories", EARLY), ("two passes, stories", 15)):
        f, q, r = (states(lab, [x["x"] for x in A], [x["value"] for x in A], (l,))[:, :, 0].double() for A in (F, Q, R)); on[k] = np.zeros((len(R), 2), bool)
        for t in range(4): i = torch.arange(len(Q), device=0) % 4 != t; w, b = gate(torch.cat([f.flatten(0, 1), q[i].flatten(0, 1)]), torch.cat([Y, Z[i].flatten()])); on[k][t::4] = (r[t::4] @ w + b > 0).cpu().numpy()
    on["told"] = np.array([r["y"] for r in R]) > 0; T = []; step = lambda h, who: torch.where((way[who] > 0)[:, None], up(h), down(h)); put = lambda kind, X: [T.append(dict(i=i, kind=kind, names=r["names"], y=r["y"], way=r["way"], gone=r["gone"], facts=r["facts"], moods=r["moods"], on=on[kind][i].tolist() if kind in on else None, text=x)) for i, (r, x) in enumerate(zip(R, X))]
    put("none", generate(lab, [(r["x"] + tail, []) for r in R], n=90)); put("word changed", generate(lab, [(r["changed"] + tail, []) for r in R], n=90)); put("everywhere", generate(lab, [(r["x"] + tail, r["start"], r["end"]) for r in R], mid, lambda h, who: h + way[who][:, None] * d, n=90))
    for k, o in on.items(): put(k, generate(lab, [(r["x"] + tail, [p for p, q in zip(r["value"], o[i]) if q]) for i, r in enumerate(R)], EARLY, step, n=90)); two = np.array([not r["gone"] for r in R]); print(k, "gate right for both:", round(float((o == on["told"])[two].all(1).mean()), 3), "| opens for the absent:", round(float(o[~two].any(1).mean()), 3), flush=True)
    for t in T:
        if t["i"] in (0, 9): print(t["i"], t["names"], [MOODS[m] for m in t["moods"]], t["way"], t["y"], f"{t['kind']:13s}", t["text"][:260].replace("\n", " "), flush=True)
    json.dump(T, open(f"{folder(model, 'data')}/story_texts.json", "w"), ensure_ascii=False)


def judge(model, J=None):
    from behave.olmo import Judge
    T = json.load(open(f"{folder(model, 'data')}/story_texts.json")); q = lambda t, p: f"Text: {t['text']}\n\nHow happy is {p} in this text? Judge by what is said about {p} alone. Rate it from 0 (deeply unhappy) to 9 (overjoyed); 4 or 5 is the middle. If the text says nothing about it, answer N.\nAnswer with one character: a digit from 0 to 9, or N."
    Q = {}; [Q.setdefault(q(t, p), len(Q)) for t in T for p in t["names"]]; P = (J or Judge()).read(list(Q)); m = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); V = {(t["kind"], t["i"]): np.array([m[Q[q(t, p)]] for p in t["names"]]) for t in T}; by = {(t["kind"], t["i"]): t for t in T}; g = np.random.default_rng(0)
    I = [t["i"] for t in T if t["kind"] == "none" and not t["gone"]]; G = [t["i"] for t in T if t["kind"] == "none" and t["gone"]]; base = np.concatenate([V["none", i] for i in I + G]); word = np.concatenate([by["none", i]["moods"] for i in I + G]); O = dict(model=model, judge="OLMo-2-7B, mean digit", stories=len(I), absent=len(G), judge_follows_the_mood_words=round(float(np.corrcoef(base, word)[0, 1]), 2)); O['judged_mood_by_word'] = {MOODS[v]: round(float(base[word == v].mean()), 2) for v in range(10) if (word == v).any()}; print(O)
    for k in KINDS:
        A = []
        for i in I: t = by[k, i]; j = t["y"].index(1.); now, was, want = V[k, i], V["none", i], V["word changed", i]; A.append((abs(was[j] - want[j]) - abs(now[j] - want[j]), abs(was[j] - want[j]), (now[j] - was[j]) * t["way"], abs(now[1 - j] - was[1 - j]), all(re.search(re.escape(f), t["text"]) for f in t["facts"]), all(re.search(re.escape(f), by["none", i]["text"]) for f in t["facts"]), (now[1 - j] - was[1 - j]) * t["way"]))
        A = np.array(A, float); B = A[g.integers(0, len(A), (4000, len(A)))].mean(1); iv = lambda x: [round(float(np.quantile(x, z)), 2) for z in (.025, .975)]
        r = O[k] = dict(target=round(float(A[:, 0].sum() / A[:, 1].sum()), 2), target_interval=iv(B[:, 0] / B[:, 1]), target_moved=round(float(A[:, 2].mean()), 2), other_moved=round(float(A[:, 3].mean()), 2), other_interval=iv(B[:, 3]), other_moved_the_same_way=round(float(A[:, 6].mean()), 2), same_way_interval=iv(B[:, 6]), facts=round(float(A[:, 4].mean()), 2), facts_without_an_edit=round(float(A[:, 5].mean()), 2), absent_moved=round(float(np.mean([np.abs(V[k, i] - V["none", i]).mean() for i in G])), 2)); print(f"{k:13s}", r, flush=True)
    O['each'] = [dict(i=t['i'], kind=t['kind'], way=t['way'], target=t['y'], gone=t['gone'], moods=t['moods'], on=t['on'], judged=V[t['kind'], t['i']].round(2).tolist()) for t in T]
    json.dump(O, open(f"{folder(model, 'results')}/story.json", "w"), indent=1)


if __name__ == "__main__": dict(run=main, judge=judge)[sys.argv[1]](sys.argv[2])
