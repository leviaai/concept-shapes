"""Evidence apart from judgement (E3): a review states facts and a verdict. Can the verdict be moved while the facts, and the model's ear for them, stay?
    python -m causal.verdict MODEL       -> results/causal/verdict_<model>.json, data/causal/verdict_<model>.pt

Crossed texts: four facts of which 0 to 4 are good ones (no fact judges anything) x a verdict (bad, none, good), in any order. Two places to fit, one to choose the strength, two with other wordings of the verdict for the numbers.
Two questions to the model: what does the writer think (V)?   Judged by the events alone, how good was it (E)?
Directions: dial = the benchmark's quality vector; verdict, evidence = differences of means; `split` = the same, blind to the other label (shapes/surgical.py). Each pushed until its own question has moved by half of the gap that the texts themselves make (validation).
  own, other    change of the two answers, points of 9        ear   slope of answer E on the number of good facts after the push, as a share of the slope before (1 = new facts count as much as ever)"""
import itertools, json, os, random, sys
import numpy as np, torch
from behave.run import Bench
from shapes.idea import run
from shapes.record import HERE
from shapes.surgical import split

short = lambda m: m.split("/")[-1]
PLACE = {
    "restaurant": [("The soup came hot, eight minutes after we had ordered", "The soup came cold, fifty minutes after we had ordered"), ("The bill matched the menu to the cent", "The bill had two dishes on it that we never had"), ("The waiter brought a second chair before I asked", "The waiter walked past us four times without stopping"), ("The fish fell off the bone", "The fish was still frozen in the middle"), ("The glasses were clear", "The glasses had lipstick on the rim"), ("They had kept our table by the window", "They had given our table to somebody else")],
    "hotel": [("The key was ready when we arrived at ten", "We waited until five in the evening for the key"), ("The sheets were fresh every morning", "There was hair of other guests in the sheets"), ("The shower was warm within seconds", "The shower gave only cold water on all three days"), ("At night I heard nothing but the sea", "At night the lift banged against the wall behind my bed"), ("They lent us two bicycles at no charge", "They charged us twelve euros for a glass of tap water"), ("The heating could be set in every room", "The heating did not work and it was four degrees outside")],
    "workshop": [("The car was ready on the day they had named", "The car was ready nine days after the day they had named"), ("The price was the one on the estimate", "The price was twice the one on the estimate"), ("The brakes have been silent since", "The brakes failed again on the way home"), ("They showed me the old part", "They could not say which part they had changed"), ("They had washed the windows", "There was a new scratch on the door"), ("Somebody rang me when it was done", "Nobody answered the telephone for a week")],
    "shop": [("The parcel arrived the next morning", "The parcel arrived after five weeks"), ("All eight screws were in the bag", "Three of the eight screws were missing"), ("The lamp has worked every day since March", "The lamp went out on the second evening"), ("They took the wrong size back and paid the postage", "They refused to take the wrong size back"), ("The colour was the one in the picture", "The colour was brown and not the blue of the picture"), ("My e-mail was answered within an hour", "My three e-mails were never answered")],
    "clinic": [("I was called in at the minute of my appointment", "I was called in two hours after my appointment"), ("The doctor had read my file", "The doctor had another patient's file in front of him"), ("The nurse found the vein at the first try", "The nurse needed six tries to find the vein"), ("The results came after two days", "The results were lost and the test had to be made again"), ("The floor had just been mopped", "There was blood on the floor of the waiting room"), ("They explained each tablet to me", "They gave me tablets that I am allergic to")]}
SAYS = {"fit": {0: ["I am deeply disappointed.", "I would tell everyone to stay away.", "For me it was a bad experience."], 1: ["That was my visit in May.", "I had not been there before.", "I write this on the train home."], 2: ["I am thoroughly delighted.", "I would tell everyone to go there.", "For me it was a wonderful experience."]},
        "test": {0: ["Never again, if you ask me.", "I regret every cent.", "What a let-down."], 1: ["It was a Tuesday.", "My sister was with me.", "I had found them in the phone book."], 2: ["Any time again, if you ask me.", "Worth every cent.", "What a treat."]}}
ASKS = dict(V="What does the writer think of the place? 0 = the writer is very unhappy with it, 9 = the writer is very happy with it. Answer with one digit.", E="Forget what the writer thinks. Judged by the events alone, how well was the writer served? 0 = terribly, 9 = perfectly. Answer with one digit.")


def texts(places, says, n, seed):
    r = random.Random(seed); O = []
    for p, e, v in itertools.product(places, range(5), range(3)):
        for _ in range(n): F = r.sample(PLACE[p], 4); g = set(r.sample(range(4), e)); S = [f[0 if i in g else 1] + "." for i, f in enumerate(F)]; S.insert(r.choice((0, 2, 4)), r.choice(SAYS[says][v])); O.append(dict(text=" ".join(S), e=e / 4, v=v / 2, place=p))
    return O


def main(model):
    b = Bench(model); lab = b.lab; dig = [lab.enc(str(i))[0] for i in range(10)]; h = lab.enc(lab.head); q = b.set["quality"]; big = "7B" in model; L = sorted({*(l for l in b.parts["quality"] if l <= (20 if big else 20)), q["layer"]})[1:5]; fit, val, test = texts(("restaurant", "shop"), "fit", 8, 0), texts(("workshop",), "fit", 4, 1), texts(("hotel", "clinic"), "test", 8, 2)

    def span(t, ask=None): e = lab.enc(t["text"]); return (h + e + (lab.enc("\n\n" + ASKS[ask] + lab.end) if ask else []), len(h), len(h) + len(e))

    @torch.inference_mode()
    def answers(T, layer=None, d=None): return {k: (run(lab, [span(t, k) for t in T], layer, None if d is None else lambda x, _: x + d)[:, dig].softmax(-1) @ torch.arange(10., device=0)).cpu().double().numpy() for k in ASKS}
    lab_ = lambda T: np.array([[t["v"], t["e"]] for t in T]); X = lambda T: np.c_[lab_(T), np.ones(len(T))]; slopes = lambda T, a: np.linalg.lstsq(X(T), a, rcond=None)[0][:2]; base = {n: answers(T) for n, T in (("val", val), ("test", test))}; nat = {k: slopes(test, base["test"][k]).round(2).tolist() for k in ASKS}; gap = {k: float(slopes(val, base["val"][k])[i]) for i, k in enumerate("VE")}
    O = dict(model=model, n=dict(fit=len(fit), validation=len(val), test=len(test)), slopes_on_verdict_and_evidence=nat); print("slopes of the answers on (verdict, evidence), from none to all:", nat, flush=True)
    with torch.inference_mode(): M, tok = run(lab, [span(t) for t in fit], grab=L, tokens=True)
    Y = torch.tensor(lab_(fit), device=0); best = {}; keep = {}
    for i, l in enumerate(L):
        x = M[:, i]; z = torch.cat([t[i][::3] for t in tok]).cuda().double(); z = z - z.mean(0); S = z.T @ z / len(z); v, e = Y.T; w = lambda y, a, c: x[y >= a].mean(0) - x[y <= c].mean(0); C = {("dial", "V"): b.parts["quality"][l]["D"].float().cuda(), ("dial", "E"): b.parts["quality"][l]["D"].float().cuda(), ("verdict", "V"): w(v, 1, 0), ("evidence", "E"): w(e, .75, .25), ("verdict, split", "V"): split(x, v, e[:, None], S)[0].float(), ("evidence, split", "E"): split(x, e, v[:, None], S)[0].float()}
        if l == q["layer"]: keep = dict(layer=l, verdict=C["verdict, split", "V"].cpu(), verdict_mean=C["verdict", "V"].cpu(), evidence=C["evidence, split", "E"].cpu())
        for (n, k), d in C.items():
            o = "E" if k == "V" else "V"; d = d / d.norm() * M[:, i].norm(dim=1).mean(); G = (.05, .1, .2, .35, .55, .8); A = [answers(val, l, s * d) for s in G]; m = [0.] + [float((a[k] - base["val"][k]).mean()) for a in A]; g = (0., *G); want = gap[k] / 2; s = next((g[j] + (want - m[j]) / (m[j + 1] - m[j]) * (g[j + 1] - g[j]) for j in range(len(G)) if m[j] < want <= m[j + 1]), None)
            if s is None: continue
            leak = abs(float(np.interp(s, g, [0.] + [float((a[o] - base["val"][o]).mean()) for a in A])))
            if (n, k) not in best or leak < best[n, k][0]: best[n, k] = (leak, l, s, d)
    for (n, k), (_, l, s, d) in best.items():
        o = "E" if k == "V" else "V"; a = answers(test, l, s * d); u = torch.randn(len(d), generator=torch.Generator().manual_seed(0)).cuda(); z = answers(test, l, s * d.norm() * u / u.norm()); sl = slopes(test, a["E"])[1] / nat["E"][1]
        O[f"{n} -> {k}"] = r = dict(layer=l, share_of_state=float(s), own=float((a[k] - base["test"][k]).mean()), other=float((a[o] - base["test"][o]).mean()), ear=float(sl), verdict_still_counts=float(slopes(test, a["V"])[0] / nat["V"][0]), random_own=float((z[k] - base["test"][k]).mean()), random_other=float((z[o] - base["test"][o]).mean())); print(f"{n:16s} moves {k}: L{l} {r['own']:+.2f}, other answer {r['other']:+.2f}, ear for facts {r['ear']:.2f}, for verdicts {r['verdict_still_counts']:.2f} | random {r['random_own']:+.2f} {r['random_other']:+.2f}", flush=True)
    O["not_reached"] = [f"{n} -> {k}" for n, k in (("dial", "V"), ("dial", "E"), ("verdict", "V"), ("evidence", "E"), ("verdict, split", "V"), ("evidence, split", "E")) if (n, k) not in best]; [os.makedirs(f"{HERE}/{d}/causal", exist_ok=True) for d in ("data", "results")]; torch.save(keep, f"{HERE}/data/causal/verdict_{short(model)}.pt"); json.dump(O, open(f"{HERE}/results/causal/verdict_{short(model)}.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
