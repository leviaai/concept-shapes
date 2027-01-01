"""P18: the same word lands elsewhere in every text. Close the loop for each text, along the curve of natural states alone (one number, so nothing can be solved for that is not a feeling).
    python -m phase2.loop freeze         -> sha256 of the texts in phase2/manifest.json
    python -m phase2.loop MODEL          -> results/selective-phase2/<model>/loop.json, data/phase2/<model>/loop_texts.json  (phase2.read MODEL loop)
word / dial            one setting from the average of the development texts, as in P13b; dial and curve are taken over from there
word, tried / dial, tried     13 settings are tried in the text itself: 13 known words spread over the scale, 13 places of the curve; kept: own answer nearest to the goal
dial, tried for both   kept: |own answer - goal| + |movement of the other person's answer|
The place is told. Goals beyond what the words reach in the text at hand are kept: both ways have to live with them. Judged by the written text: does it follow the goal?"""
import json, random, sys
import numpy as np, torch
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import ASK, FIT, folder, sentences, short, words
from .implied import ORDER
from .locate_new import ALL
from .switch import run
from .whole import AGAIN, BANDS, RATE, digest, go, texts

N = 13


def confirmation(): W, c, out = words(); return texts(240, 4242, ALL, [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1], 1., more=True)


def main(model):
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); W, c, out = words(); old = [w for w, o in zip(W, out) if not o]; head = E(lab.head); dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); rate = lambda lo: (lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1); P13 = json.load(open(f"{folder(model)}/whole_confirm.json")); name = P13["chosen"]["dial"]; kind, band, rank = name.split(", "); assert kind == "kernel"; rank = None if rank.startswith("all") else int(rank.split()[0]); L = tuple(BANDS[band]); goals = np.array(P13["goals"]); curve = np.array(P13["development"][name]["curve"]) + 1e-6 * np.arange(N); grid = np.linspace(0, 1, N)
    R = confirmation(); assert digest(R) == json.load(open(f"{HERE}/phase2/manifest.json"))["loop"]["sha256"]; n = len(R)
    X, q = sentences(lab, old, FIT, 10, 0); M = run(lab, [(x, len(x) - 1) for x in X], grab=L)[1].reshape(10, len(old), len(L), -1).mean(0); own = rate(go(lab, q(X, ASK["pleasant"]))).reshape(10, -1).mean(0); U = [torch.linalg.svd(M[:, j] - M[:, j].mean(0), full_matrices=False)[2].T for j in range(len(L))]
    def put(u): w = torch.exp(-((9 * torch.tensor(u, device=0)[:, None] - own[None]) ** 2) / (2 * .7 ** 2)) + 1e-9; S = torch.einsum("nw,wlc->nlc", (w / w.sum(1, keepdim=True)).float(), M); return {l: (S[:, j], U[j][:, :rank] if rank else None) for j, l in enumerate(L)}
    def tokens(r, new=None):
        x = list(head); p = None
        for s in r["pieces"]:
            x = x + (E(s) if isinstance(s, str) else E(" " + (new if new and s[1] == r["who"] else s[0]))); p = len(x) - 1 if not isinstance(s, str) and s[1] == r["who"] else p
        return x, p
    T = [tokens(r) for r in R]; ask = lambda x, s: x + E("\n\n" + s + lab.end); rt = lambda i, j, f=RATE: f.format(R[i]["pair"][j]); b = [rate(go(lab, [ask(x, rt(i, j)) for i, (x, _) in enumerate(T)])).cpu().numpy() for j in (0, 1)]; g = random.Random(6); goal = np.array([g.choice([v for v in goals if abs(v - float(a)) >= 1]) for a in b[0]])
    D = texts(160, 1, ("Emma", "Jack", "Maria", "Oscar", "Sarah", "David"), [w for w in old if abs(c[W.index(w)][0]) > 1], 1., more=True); g2 = np.random.default_rng(0); J = [(i, w) for w in old for i in g2.permutation(160)[:10]]; story = rate(go(lab, [ask(tokens(D[i], w)[0], RATE.format(D[i]["who"])) for i, w in J])).reshape(len(old), 10).mean(1).cpu().numpy(); order = np.argsort(story); some = [old[order[int(round(k))]] for k in np.linspace(0, len(old) - 1, N)]
    J = [(i, k) for i in range(n) for k in range(N)]; f = lambda X, j, **kw: rate(go(lab, [ask(x, rt(i, j)) for (i, _), x in zip(J, X)], **kw)).reshape(n, N).cpu().numpy(); XD, kw = [T[i][0] for i, _ in J], dict(P=[[T[i][1]] for i, _ in J], put=put(np.array([grid[k] for _, k in J]))); yd, od = (f(XD, j, **kw) for j in (0, 1)); XW = [tokens(R[i], some[k])[0] for i, k in J]; yw, ow = (f(XW, j) for j in (0, 1))
    G = goal[:, None]; near = [old[int(np.abs(story - v).argmin())] for v in goal]; kw_ = np.abs(yw - G).argmin(1); kd = np.abs(yd - G).argmin(1); kb = (np.abs(yd - G) + np.abs(od - b[1][:, None])).argmin(1); O = dict(model=model, dial=name, goals=[round(float(v), 2) for v in goals], words_tried=some, reachable=dict(words=round(float((np.abs(yw - G).min(1) <= 1).mean()), 3), dial=round(float((np.abs(yd - G).min(1) <= 1).mean()), 3))); Tx = []; XT = [x for x, _ in T]; P = [[p] for _, p in T]; print({k: v for k, v in O.items()}, flush=True)
    ways = {"none": (XT, {}), "word": ([tokens(r, w)[0] for r, w in zip(R, near)], {}), "word, tried": ([tokens(r, some[k])[0] for r, k in zip(R, kw_)], {}), "dial": (XT, dict(P=P, put=put(np.interp(goal, curve, grid)))), "dial, tried": (XT, dict(P=P, put=put(grid[kd]))), "dial, tried for both": (XT, dict(P=P, put=put(grid[kb])))}; o0 = rate(go(lab, [ask(x, rt(i, 0, ORDER)) for i, x in enumerate(XT)])).cpu().numpy()
    for w, (X, kw) in ways.items():
        a, o, a2 = (rate(go(lab, [ask(x, s) for x, s in zip(X, S)], **kw)).cpu().numpy() for S in ([rt(i, 0) for i in range(n)], [rt(i, 1) for i in range(n)], [rt(i, 0, ORDER) for i in range(n)])); e, m = np.abs(a - goal), np.abs(o - b[1]); facts = {}
        for k in R[0]["facts"]: A = go(lab, [ask(x, r["facts"][k][0]) for x, r in zip(X, R)], n=6, **kw); facts[k] = round(float(np.mean([(v.split() or [""])[0].strip(".,!*") == r["facts"][k][1] for v, r in zip(A, R)])), 3)
        O[w] = dict(target_error=round(float(e.mean()), 2), within_one=round(float((e <= 1).mean()), 3), other=dict(mean=round(float(m.mean()), 2), median=round(float(np.median(m)), 2), p95=round(float(np.quantile(m, .95)), 2)), both=round(float(((e <= 1) & (m <= .5)).mean()), 3), other_wording_follows_the_goal=round(float(np.corrcoef(a2, goal)[0, 1]), 2), facts=facts); print(f"{w:22s}", O[w], flush=True)
        Tx += [dict(i=i, kind=w, goal=round(float(goal[i]), 2), target=True, pair=r["pair"], acts=r["acts"], numbers=r["numbers"], own=round(float(a[i]), 2), text=t) for i, (r, t) in enumerate(zip(R, go(lab, [ask(x, AGAIN) for x in X], n=90, size=80, **kw)))]
    json.dump(Tx, open(f"{HERE}/data/phase2/{short(model)}/loop_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/loop.json", "w"), indent=1)


def freeze(): R = confirmation(); p = f"{HERE}/phase2/manifest.json"; M = json.load(open(p)); M["loop"] = dict(sha256=digest(R), items=len(R), made_by="phase2.loop.confirmation()"); json.dump(M, open(p, "w"), indent=1); print(M["loop"])


if __name__ == "__main__": freeze() if sys.argv[1] == "freeze" else main(sys.argv[1])
