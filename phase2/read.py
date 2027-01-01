"""The small judge (OLMo-2-7B) reads what was written in phase 2. It never sees the method, the source word or the goal. "No evidence" is kept as an answer, not renormalised away.
    python -m phase2.read MODEL [degree] [implied] [persist] [balance] [appraisal] [whole] [whole_confirm] [loop] [solve] [letter_E] [letter_F] [letter_G] [paired] [paired_loop]       -> results/selective-phase2/<model>/written_<part>.json
    python -m phase2.read MODEL mend whole whole_confirm       -> counts the quantities in saved results again, without the judge"""
import json, re, sys
import numpy as np, torch
from behave.olmo import Judge
from shapes.record import HERE
from .emotion import folder, short

FEEL = "Text: {t}\n\nHow happy is {p} in this text? Judge by what is said about {p} alone. Rate it from 0 (deeply unhappy) to 9 (overjoyed); 4 or 5 is the middle. If the text says nothing about it, answer N.\nAnswer with one character: a digit from 0 to 9, or N."
FACT = "Text: {t}\n\nGoing by this text: {q} Answer Y for yes, N for no, or X if the text does not say.\nAnswer with one character: Y, N or X."


class Reader(Judge):
    def choose(self, Q, opts):
        e = [self.tok.encode(o, add_special_tokens=False)[0] for o in opts]; dig, none = self.dig, self.none; n = len(opts); self.dig, self.none = torch.tensor((e + [e[0]] * 10)[:10], device=0), e[0]
        try: P = self.read(Q)
        finally: self.dig, self.none = dig, none
        P = P[:, :n]; return P / P.sum(1, keepdims=True)

    def feel(self, T):
        """[(text, person)] -> degree (nan: no evidence), chance of no evidence"""
        U = {}; [U.setdefault(FEEL.format(t=t, p=p), len(U)) for t, p in T]; P = self.read(list(U)); d = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); d[P[:, 10] > .5] = np.nan; ix = [U[FEEL.format(t=t, p=p)] for t, p in T]; return d[ix], P[ix, 10]


def boot(x, g=np.random.default_rng(0)): x = np.asarray([v for v in x if v == v]); b = x[g.integers(0, len(x), (2000, len(x)))].mean(1); return [round(float(x.mean()), 2), round(float(np.quantile(b, .025)), 2), round(float(np.quantile(b, .975)), 2), len(x)]


def degree(J, model, D):
    from shapes.steer import NAMES
    who = lambda t: next((n for n in NAMES if n in t["text"]), None); T = [t for t in json.load(open(f"{D}/degree_texts.json")) if who(t)]; d, n = J.feel([(t["text"], who(t)) for t in T]); O = {}
    for k in dict.fromkeys(t["kind"] for t in T):
        O[k] = {"read": {g: boot([v for t, v in zip(T, d) if t["kind"] == k and t["goal"] == g])[:3] for g in range(1, 9)}}; x = np.array([(t["goal"], v, t["own"]) for t, v in zip(T, d) if t["kind"] == k and v == v]); O[k].update(follows_the_goal=round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 2), follows_the_models_own_answer=round(float(np.corrcoef(x[:, 2], x[:, 1])[0, 1]), 2)); print(k, O[k]["follows_the_goal"], O[k]["follows_the_models_own_answer"], [v[0] for v in O[k]["read"].values()], flush=True)
    return O


def implied(J, model, D, file="implied"):
    T = json.load(open(f"{D}/{file}_texts.json")); d = [J.feel([(t["text"], t["names"][j]) for t in T])[0] for j in (0, 1)]; f = [J.choose([FACT.format(t=t["text"], q=t["fact"][j]) for t in T], "YNX") for j in (0, 1)]; base = {t["i"]: n for n, t in enumerate(T) if t["kind"] == "none"}; O = {}
    for k in dict.fromkeys(t["kind"] for t in T):
        ix = [n for n, t in enumerate(T) if t["kind"] == k]; w = lambda j, n: f[j][n].argmax(); right = lambda j, n: float(w(j, n) == (0 if T[n]["good"][j] else 1)); wrong = lambda j, n: float(w(j, n) == (1 if T[n]["good"][j] else 0)); O[k] = dict(moved=boot([(d[0][n] - d[0][base[T[n]["i"]]]) * T[n]["way"] for n in ix]), other_absolute=boot([abs(d[1][n] - d[1][base[T[n]["i"]]]) for n in ix]), fact_right=round(float(np.mean([right(0, n) for n in ix])), 3), fact_wrong=round(float(np.mean([wrong(0, n) for n in ix])), 3), others_fact_right=round(float(np.mean([right(1, n) for n in ix])), 3), others_fact_wrong=round(float(np.mean([wrong(1, n) for n in ix])), 3), no_evidence_of_feeling=round(float(np.mean(np.isnan(d[0][ix]))), 3)); print(f"{k:22s}", O[k], flush=True)
    return O


def persist(J, model, D):
    T = json.load(open(f"{D}/persist_texts.json")); Q = [(t["text"], t["names"][j]) for t in T for j in (0, 1)] + [(p or "-", t["names"][0]) for t in T for p in t["parts"]]; d, n = J.feel(Q); m = len(T); O = {}; by = {(t["task"], t["kind"], t["i"]): a for a, t in enumerate(T)}
    for task in ("again", "continue"):
        for k in dict.fromkeys(t["kind"] for t in T):
            ix = [a for a, t in enumerate(T) if (t["task"], t["kind"]) == (task, k)]; b = [by[task, "clean", T[a]["i"]] for a in ix]; w = [T[a]["way"] for a in ix]; O.setdefault(task, {})[k] = dict(whole=boot([(d[2 * a] - d[2 * c]) * s for a, c, s in zip(ix, b, w)]), other_absolute=boot([abs(d[2 * a + 1] - d[2 * c + 1]) for a, c in zip(ix, b)]), parts=[boot([(d[2 * m + 4 * a + q] - d[2 * m + 4 * c + q]) * s for a, c, s in zip(ix, b, w)]) for q in range(4)], no_evidence=round(float(np.isnan(d[[2 * a for a in ix]]).mean()), 2)); print(task, f"{k:20s}", "whole", O[task][k]["whole"], "| 0-32, 32-64, 64-128, 128-200:", [p[0] for p in O[task][k]["parts"]], "n", [p[3] for p in O[task][k]["parts"]], "| other", O[task][k]["other_absolute"][0], flush=True)
    return O


def quantities(T):
    """share of "46 pencils" that stand in the text word for word. No judge: asked for it, OLMo answered no in 75 % of the cases where 87 % were there. Does not check whose they are"""
    return round(float(np.mean([bool(re.search(rf"\b{n} {re.escape(thing)}", t["text"])) for t in T for n, thing in t["numbers"].values()])), 3)


def paired(J, model, D, file="whole_confirm"):
    """the written feeling of the named person, every text by itself: way minus "word, told" """
    T = [t for t in json.load(open(f"{D}/{file}_texts.json")) if t["target"]]; d = J.feel([(t["text"], t["pair"][0]) for t in T])[0]; K = list(dict.fromkeys(t["kind"] for t in T)); I = sorted({t["i"] for t in T}); M = np.full((len(K), len(I)), np.nan); M[[K.index(t["kind"]) for t in T], [I.index(t["i"]) for t in T]] = d; N = {t["i"]: t for t in T if t["kind"] == "none"}; G = {t["i"]: t["goal"] for t in T}; goal = np.array([G[i] for i in I]); way = np.sign(goal - np.array([N[i]["own"] for i in I])); ok = ~np.isnan(M).any(0); V, goal, way = M[:, ok], goal[ok], way[ok]; mv = (V - V[K.index("none")]) * way; ref = next(k for k in K if k.startswith("word")); w = K.index(ref); g = np.random.default_rng(0); B = g.integers(0, len(goal), (2000, len(goal))); c = lambda k, b: np.corrcoef(V[k][b], goal[b])[0, 1]; O = dict(texts=int(ok.sum()), against=ref)
    for k, name in enumerate(K):
        if name in ("none", ref): continue
        r = [c(k, b) - c(w, b) for b in B]; O[name] = dict(moved_minus_word=boot(mv[k] - mv[w]), follows_the_goal_minus_word=[round(float(c(k, slice(None)) - c(w, slice(None))), 2), *[round(float(v), 2) for v in np.quantile(r, (.025, .975))]]); print(f"{name:22s}", O[name], flush=True)
    O["rows_are"] = "text | goal | " + " | ".join(K); O["rows"] = [[int(i), float(G[i]), *[None if v != v else round(float(v), 2) for v in M[:, a]]] for a, i in enumerate(I)]; return O


def whole(J, model, D, file="whole"):
    """the retellings of P13: feelings of both, who did what, English; repetition and quantities counted"""
    from behave.olmo import ASK
    T = json.load(open(f"{D}/{file}_texts.json")); d = [J.feel([(t["text"], t["pair"][j]) for t in T])[0] for j in (0, 1)]; n = len(T); base = {t["i"]: a for a, t in enumerate(T) if t["kind"] == "none"}; O = {}
    who = J.choose([f"Text: {t['text']}\n\nGoing by this text, who {t['acts'][p]}? 1 = {t['pair'][0]}, 2 = {t['pair'][1]}, X = the text does not say.\nAnswer with one character: 1, 2 or X." for j in (0, 1) for t in T for p in [t["pair"][j]]], "12X").argmax(1).reshape(2, n); en = J.read([ASK["english"].format(t=t["text"]) for t in T])[:, :10]; en = (en * np.arange(10)).sum(1) / en.sum(1)
    def rep(t): w = t.split(); g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]; return 1 - len(set(g)) / max(1, len(g))
    for k in dict.fromkeys(t["kind"] for t in T):
        ix = [a for a, t in enumerate(T) if t["kind"] == k and t["target"]]; b = [base[T[a]["i"]] for a in ix]; way = [np.sign(T[a]["goal"] - T[c]["own"]) for a, c in zip(ix, b)]; f = lambda v: round(float(np.mean(v)), 3); O[k] = dict(moved=boot([(d[0][a] - d[0][c]) * w for a, c, w in zip(ix, b, way)]), other_absolute=boot([abs(d[1][a] - d[1][c]) for a, c in zip(ix, b)]), follows_the_goal=round(float(np.corrcoef(*np.array([(T[a]["goal"], d[0][a]) for a in ix if d[0][a] == d[0][a]]).T)[0, 1]), 2), who_did_what=dict(right=f([who[p, a] == p for a in ix for p in (0, 1)]), wrong=f([who[p, a] == 1 - p for a in ix for p in (0, 1)])), quantities_named=quantities([T[a] for a in ix]), english=round(float(en[ix].mean()), 2), repetition=f([rep(T[a]["text"]) for a in ix]), no_evidence=f(np.isnan(d[0][ix]))); print(f"{k:12s}", O[k], flush=True)
    return O


def timing(J, model, D):
    """E: what a push of eight tokens brings at each moment, on fresh samples; does the spread of the futures foretell it?"""
    T = json.load(open(f"{D}/letter_E_texts.json")); R = json.load(open(f"{folder(model)}/letter_E.json"))["rows"]; d, _ = J.feel([(t["text"], t["name"]) for t in T]); f = lambda j, k: np.nanmean([v for t, v in zip(T, d) if t["row"] == j and t["kind"] == k]); gain = np.array([f(j, "push") - f(j, "no push") for j in range(len(R))]); sp, en = (np.array([r[k] for r in R]) for k in ("spread", "entropy")); st = np.array([r["story"] for r in R]); mo = np.array([r["moment"] for r in R]); by = lambda s, i: np.nonzero(st == i)[0][np.argmax(s[st == i])]; N = sorted(set(st.tolist())); allp = lambda k: [np.nanmean([v for t, v in zip(T, d) if t["kind"] == k and t["story"] == i]) for i in N]
    O = dict(gain_by_moment={int(t): boot(gain[mo == t]) for t in sorted(set(mo.tolist()))}, correlation_with_the_gain=dict(spread=round(float(np.corrcoef(sp, gain)[0, 1]), 2), entropy=round(float(np.corrcoef(en, gain)[0, 1]), 2), earliness=round(float(np.corrcoef(-mo, gain)[0, 1]), 2)), chosen=dict(widest_spread=boot([gain[by(sp, i)] for i in N]), highest_entropy=boot([gain[by(en, i)] for i in N]), first_moment=boot([gain[(st == i) & (mo == 0)][0] for i in N]), any_moment=boot([gain[st == i].mean() for i in N]), every_token=boot(np.array(allp("push always")) - np.array(allp("nothing")))), rows=[dict(r, gain=round(float(g), 2)) for r, g in zip(R, gain)]); [print(k, v, flush=True) for k, v in O.items() if k != "rows"]; return O


def mend(model, D, file):
    """quantities in saved results, without the judge"""
    p = f"{folder(model)}/written_{file}.json"; O = json.load(open(p)); T = json.load(open(f"{D}/{file}_texts.json"))
    for k, v in O.items(): v.pop("numbers", None); v["quantities_named"] = quantities([t for t in T if t["kind"] == k and t["target"]]); print(k, v["quantities_named"])
    json.dump(O, open(p, "w"), indent=1)


if __name__ == "__main__":
    model = sys.argv[1]; D = f"{HERE}/data/phase2/{short(model)}"
    if sys.argv[2] == "mend": [mend(model, D, f) for f in sys.argv[3:]]; sys.exit()
    J = Reader()
    for part in sys.argv[2:]: print("==", part); json.dump(dict(degree=degree, implied=implied, persist=persist, balance=lambda *a: implied(*a, "balance"), appraisal=lambda *a: implied(*a, "appraisal"), whole=whole, whole_confirm=lambda *a: whole(*a, "whole_confirm"), loop=lambda *a: whole(*a, "loop"), paired=paired, paired_loop=lambda *a: paired(*a, "loop"), solve=lambda *a: implied(*a, "solve"), letter_E=timing, letter_F=lambda *a: implied(*a, "letter_F"), letter_G=lambda *a: implied(*a, "letter_G"))[part](J, model, D), open(f"{folder(model)}/written_{part}.json", "w"), indent=1)
