"""P15: hold the feeling, leave the owner.   python -m phase2.keep MODEL      -> results/selective-phase2/<model>/keep.json
dial of phase2.whole at the right place, on development texts (lesson names and words; curve on one third, scores on the rest): overwrite the whole state | only inside the span of the k main directions in which the mean states of the known feeling words differ, layer by layer | bands. For each: distance from the goal, movement of the other person (own answers), and what is left of the owner: the late score "Nora's rather than the other's?" of phase2.locate, read in the edited pass
misses: what goes wrong in finding the place, by layout, on the test texts of P13 (seen)"""
import json, sys
from collections import Counter
import numpy as np, torch
from shapes.steer import NAMES, Lab
from .emotion import ASK, FIT, folder, sentences, words
from .locate import read, rivals
from .locate_new import ALL
from .switch import run
from .whole import RATE, WORD, Finder, go, texts

BANDS = {"3": (3,), "3-7": range(3, 8), "3-11": range(3, 12), "3-15": range(3, 16)}; RANKS = (1, 4, 16, 48)


def main(model):
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); W, c, out = words(); old = [w for w, o in zip(W, out) if not o]; V = [w for w, v, o in zip(W, c, out) if not o and abs(v[0]) > 1]; N = [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1]; head = E(lab.head); dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); rate = lambda lo: (lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1); layers = tuple(range(3, 16)); O = dict(model=model); g = np.random.default_rng(1)
    X, q = sentences(lab, old, FIT, 10, 0); M = run(lab, [(x, len(x) - 1) for x in X], grab=layers)[1].reshape(10, len(old), len(layers), -1).mean(0); own = rate(go(lab, q(X, ASK["pleasant"]))).reshape(10, -1).mean(0); U = [torch.linalg.svd(M[:, j] - M[:, j].mean(0), full_matrices=False)[2].T for j in range(len(layers))]
    def kernel(u): w = torch.exp(-((9 * u[:, None] - own[None]) ** 2) / (2 * .7 ** 2)) + 1e-9; return torch.einsum("nw,wlc->nlc", (w / w.sum(1, keepdim=True)).float(), M)
    def tokens(r, new=None):
        x = list(head); P = {}
        for p in r["pieces"]:
            x = x + (E(p) if isinstance(p, str) else E(" " + (new if new and p[1] == r["who"] else p[0])))
            if not isinstance(p, str): P[p[1]] = len(x) - 1
        return x, P
    D = texts(144, 31, NAMES, V, 1.); T = [tokens(r) for r in D]; ask = lambda x, p: x + E("\n\n" + RATE.format(p) + lab.end); A, B = ([ask(x, r["pair"][j]) for (x, _), r in zip(T, D)] for j in (0, 1)); P = [[p[r["who"]]] for (_, p), r in zip(T, D)]; a0, b0 = (rate(go(lab, x)).cpu().numpy() for x in (A, B)); cal, rest = list(range(48)), list(range(48, 144)); grid = torch.linspace(0, 1, 13, device=0)
    J = [(i, w) for w in old for i in g.permutation(48)[:10]]; story = rate(go(lab, [ask(tokens(D[i], w)[0], D[i]["who"]) for i, w in J])).reshape(len(old), 10).mean(1).cpu().numpy(); z = np.sort(story); k = len(old) // 10; goals = np.linspace(z[:k].mean(), z[-k:].mean(), 8); goal = np.array([g.choice([v for v in goals if abs(v - a0[i]) >= 1]) for i in rest]); near = [old[int(np.abs(story - v).argmin())] for v in goal]
    def show(name, a, b): e, o = np.abs(a - goal), np.abs(b - b0[rest]); O[name] = dict(target_error=round(float(e.mean()), 2), other=round(float(o.mean()), 2), other_over_half=round(float((o > .5).mean()), 2), both=round(float(((e <= 1) & (o <= .5)).mean()), 3)); print(f"{name:26s}", O[name], flush=True)
    w = [tokens(D[i], v)[0] for i, v in zip(rest, near)]; show("word written", *(rate(go(lab, [ask(x, D[i]["pair"][j]) for x, i in zip(w, rest)])).cpu().numpy() for j in (0, 1)))
    for bn, band in BANDS.items():
        for rank in (None, *RANKS):
            put = lambda u: {l: (S[:, layers.index(l)], None if rank is None else U[layers.index(l)][:, :rank]) for S in [kernel(u)] for l in band}; J = [(i, n) for i in cal for n in range(13)]; cu = torch.cummax(rate(go(lab, [A[i] for i, _ in J], [P[i] for i, _ in J], put(grid[[n for _, n in J]]))).reshape(48, 13).mean(0), 0).values.cpu().numpy() + 1e-6 * np.arange(13); u = torch.tensor(np.interp(goal, cu, grid.cpu().numpy()), device=0); pt = put(u); show(f"layers {bn}, " + ("all of the state" if rank is None else f"{rank} directions"), *(rate(go(lab, [x[i] for i in rest], [P[i] for i in rest], pt)).cpu().numpy() for x in (A, B)))
    R = texts(320, 2, ALL, N); F = Finder(lab, V); L = read(lab, R, F.mood, True, WORD); found = F(R); C = {}
    for r, l, f in zip(R, L, found):
        if not r["target"]: continue
        t = [p - l["start"] for p, w in l["P"].items() if w == r["who"]]; k = "right" if f == t else "word not detected" if t[0] + l["start"] not in l["at"] else "given to nobody" if not f else "the other's word" if t[0] not in f else "both words"; C.setdefault(r["layout"], Counter())[k] += 1
    O["misses"] = {k: dict(v) for k, v in C.items()}; O["who counts as a person"] = dict(Counter(n for r in R for n in rivals(r)[0] if n not in ALL)); print(O["misses"], O["who counts as a person"], flush=True); json.dump(O, open(f"{folder(model)}/keep.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
