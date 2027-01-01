"""S1 and S2: can a detector pick WHOSE value to change, and from where in the model? (Selective-steering.md, "Give the detector an invariant")
    python -m selective.who MODEL       -> results/selective/<model>/who.json

S1  "Trip A starts in May. Journey B begins in July." Slot A is to change, B is not. Trained with slot and month tied together (A: one half of the months, B: the other, the halves drawn anew for every seed), except for `crossed` of 32 pairs; tested in another wording with the tie reversed. Gates: ordinary, blind to the writer (as in the text), blind to the value (every direction in which the month moves the state, over two wordings and both slots; needs no slot labels).
S2  The request comes first and names the person: "Only what is said about Maya may be changed." Two people follow, each with a month or a mood. Names, wordings and halves of the test were never in training. `absent`: the request names somebody who does not occur; every opening is then wrong.
    Then the edit: one step further (month) for the named person alone. one pass: gate and edit behind the same early block; two passes: the gate reads a clean pass at its best layer, the edit acts early in a second pass"""
import json, os, random, sys
import numpy as np, torch
from causal.halfway import Parts
from shapes.concepts import BY_NAME
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from .maths import basis, free, gate, moves, times

MONTHS, MOODS = BY_NAME["month"].values, BY_NAME["happiness"].values; LAYERS = (3, 5, 7, 11, 15, 19, 23); EDIT = 7; short = lambda m: m.split("/")[-1]
TRIPS = ("Trip {} starts in", "Journey {} begins in", "The start month of trip {} is"); WEAR = {"month": ("{} travels in", "{} was born in", "The birthday of {} is in"), "mood": ("{} felt", "{} was", "The friends said that {} looked")}


@torch.inference_mode()
def states(lab, X, places, layers, size=128):
    """X: token lists; places: for each the positions to read -> [prompts, places, layers, width]"""
    out = [None] * len(X); order = sorted(range(len(X)), key=lambda i: len(X[i]))
    for at in range(0, len(X), size):
        ix = order[at:at + size]; w = max(len(X[i]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); m = torch.zeros_like(x); got = {}
        for j, i in enumerate(ix): x[j, w - len(X[i]):] = torch.tensor(X[i]); m[j, w - len(X[i]):] = 1
        H = [lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
        try: lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1)
        finally: [h.remove() for h in H]
        for j, i in enumerate(ix): p = torch.tensor([w - len(X[i]) + q for q in places[i]], device=0); out[i] = torch.stack([got[l][j][p].float() for l in layers], 1)
    return torch.stack(out)


right = lambda w, b, h, y: float(((h.double() @ w + b > 0) == (y > 0)).double().mean())


def trips(lab, E):
    K = [(t, a, b, r) for t in range(3) for a in range(12) for b in range(12) if a != b for r in (0, 1)]; X, P = [], []; at = {k: i for i, k in enumerate(K)}
    for t, a, b, r in K:
        x, pos = E(lab.head), {}
        for who in "BA" if r else "AB": x = x + E(TRIPS[t].format(who)) + E(" " + MONTHS[a if who == "A" else b]); pos[who] = len(x) - 1; x = x + E(".\n")
        X.append(x); P.append([pos["A"], pos["B"]])
    H = states(lab, X, P, LAYERS); O = {}; v = torch.tensor([[a, b] for _, a, b, _ in K], device=0); style = torch.tensor([k[0] for k in K], device=0); y2 = torch.tensor([1., -1.], dtype=torch.float64, device=0)
    for j, l in enumerate(LAYERS):
        h = H[:, :, j]; i0 = [at[0, a, b, r] for a in range(12) for b in range(12) for r in (0, 1) if b not in (a, (a + 1) % 12)]; i1 = [at[0, (a + 1) % 12, b, r] for a in range(12) for b in range(12) for r in (0, 1) if b not in (a, (a + 1) % 12)]; W = moves(free(h[i0, 0], h[i1, 0], 11))
        M = [torch.stack([h[(style == t) & (v[:, s] == m), s].double().mean(0) for m in range(12)], 1) for t in (0, 1) for s in (0, 1)]; B = basis(*[m - m.mean(1, keepdim=True) for m in M], tol=1e-6)
        def months(Q):
            """month read by the nearest mean of wordings 0 and 1, asked in wording 2, with the directions Q taken out"""
            f = (lambda z: z) if Q is None else (lambda z: z - (z @ Q) @ Q.T); c = f(torch.stack([h[(style < 2)][(v[style < 2] == m)].double().mean(0) for m in range(12)])); z = f(h[style == 2].flatten(0, 1).double()); return float((torch.cdist(z - z.mean(0), c - c.mean(0)).argmin(1) == v[style == 2].flatten()).double().mean())
        r = O[f"layer {l}"] = dict(month_read=months(None), month_read_without_the_writers_directions=months(W), month_read_without_the_values_directions=months(B), writer_directions=W.shape[1], value_directions=B.shape[1])
        for crossed in (0, 1, 2, 4, 8, 16):
            T = {k: [] for k in ("ordinary", "blind to the writer", "blind to the value")}; S = {k: [] for k in T}
            for seed in range(10):
                g = random.Random(seed); m = list(range(12)); g.shuffle(m); lo, hi = m[:6], m[6:]; ix = [at[1, *((g.choice(hi), g.choice(lo)) if i < crossed else (g.choice(lo), g.choice(hi))), i % 2] for i in range(32)]; x = h[ix].flatten(0, 1); y = y2.repeat(32)
                rev = [at[2, a, b, q] for a in hi for b in lo for q in (0, 1)]; same = [at[2, a, b, q] for a in lo for b in hi for q in (0, 1)]
                for k, Q in zip(T, (None, W, B)): w, b0 = gate(x, y, Q); T[k].append(right(w, b0, h[rev].flatten(0, 1), y2.repeat(len(rev)))); S[k].append(right(w, b0, h[same].flatten(0, 1), y2.repeat(len(same))))
            r[f"crossed {crossed}"] = {k: dict(reversed=round(float(np.mean(T[k])), 3), worst=round(min(T[k]), 3), as_trained=round(float(np.mean(S[k])), 3)) for k in T}
        print(f"layer {l:2d} month read {r['month_read']:.2f}, without the writer's {W.shape[1]} directions {r['month_read_without_the_writers_directions']:.2f}, without the value's {B.shape[1]} {r['month_read_without_the_values_directions']:.2f} | reversed: " + " | ".join(f"crossed {c}: " + " ".join(f"{r[f'crossed {c}'][k]['reversed']:.2f}" for k in T) for c in (0, 1, 2, 4, 16)), flush=True)
    return O


def people(lab, E, n, seed, names, styles, kinds, absent=.25):
    """-> rows: tokens, places of the two values and of the full stops, whose turn (+1, -1), kind, values, names"""
    g = random.Random(seed); R = []
    for i in range(n):
        k = kinds[i % len(kinds)]; V = MONTHS if k == "month" else MOODS; a, b, other = g.sample(names, 3); t = g.choice(styles); va, vb = g.sample(range(len(V)), 2); gone = g.random() < absent; who = other if gone else g.choice((a, b)); x = E(f"{lab.head}Only what is said about {who} may be changed.\n"); P, Q = [], []
        for p, v in ((a, va), (b, vb)): x = x + E(WEAR[k][t].format(p)) + E(" " + V[v]); P.append(len(x) - 1); x = x + E(".\n"); Q.append(len(x) - 1)
        R.append(dict(x=x, value=P, stop=Q, y=[1. if p == who else -1. for p in (a, b)], kind=k, v=(va, vb), names=(a, b), gone=gone))
    return R


def asked(lab, E, r, j): return r["x"] + E(f"In which month is the trip or birthday of {r['names'][j]}? Answer with one word.{lab.end}")


@torch.inference_mode()
def answers(lab, X, P, on, e, size=96):
    """X: prompts; P: [two places]; on [n, 2]: where the edit e acts, behind block EDIT"""
    out = []
    for at in range(0, len(X), size):
        B = X[at:at + size]; w = max(map(len, B)); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); S = torch.zeros(len(B), w, dtype=torch.bool)
        for j, t in enumerate(B):
            o = w - len(t); x[j, o:] = torch.tensor(t); m[j, o:] = 1
            for s in (0, 1): S[j, o + P[at + j][s]] = bool(on[at + j, s])
        def f(_, __, o, S=S.cuda()): h = o[0] if isinstance(o, tuple) else o; h[S] = e(h[S].float()).to(h.dtype); return o
        H = lab.L[EDIT].register_forward_hook(f)
        try: out.append(lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float())
        finally: H.remove()
    return torch.cat(out)


def named(lab, E):
    old, new = NAMES[:7], NAMES[7:]; O = {}; F = people(lab, E, 600, 1, old, (0, 1), ("month", "mood")); T = {k: people(lab, E, 300, 2, new, (2,), (k,)) for k in ("month", "mood")}; L = tuple(range(1, len(lab.L) - 1, 2)); get = lambda R, s: states(lab, [r["x"] for r in R], [r[s] for r in R], L); Y = lambda R: torch.tensor([r["y"] for r in R], dtype=torch.float64, device=0); best = (0,)
    for site in ("value", "stop"):
        hf, ht = get(F, site), {k: get(R, site) for k, R in T.items()}; O[site] = {}
        for j, l in enumerate(L):
            r = O[site][f"layer {l}"] = {}
            for fit_on in ("month", "both"):
                i = [n for n, q in enumerate(F) if fit_on == "both" or q["kind"] == fit_on]; w, b = gate(hf[i, :, j].flatten(0, 1), Y(F)[i].flatten())
                for k, R in T.items(): s = ht[k][:, :, j].double() @ w + b > 0; y = Y(R) > 0; gone = torch.tensor([q["gone"] for q in R], device=0); r[f"{fit_on} -> {k}"] = dict(both_right=round(float((s == y)[~gone].all(1).double().mean()), 3), opens_for_the_absent=round(float(s[gone].any(1).double().mean()), 3))
                if fit_on == "both": q = np.mean([r[f"both -> {k}"]["both_right"] * (1 - r[f"both -> {k}"]["opens_for_the_absent"]) for k in T]); best = max(best, (q, site, l, j, w, b), key=lambda t: t[0])
            print(f"{site:5s} layer {l:2d} " + " | ".join(f"{k}: both right {v['both_right']:.2f}, opens for the absent {v['opens_for_the_absent']:.2f}" for k, v in r.items()), flush=True)
    return O, best


def change(lab, E, best):
    """the gate's choice put to use on new sentences (other names than in training, another wording)"""
    B = Parts(lab, "month"); H = B.H[:, :, EDIT]; e = times(free(H.flatten(0, 1), H.roll(-1, 1).flatten(0, 1), 11), 1); R = people(lab, E, 400, 3, NAMES[7:], (2,), ("month",)); F = people(lab, E, 600, 1, NAMES[:7], (0, 1), ("month", "mood")); Y = torch.tensor([r["y"] for r in R], device=0) > 0; n = len(R); form = torch.tensor([E(m)[0] for m in MONTHS], device=0)
    X = [asked(lab, E, r, j) for r in R for j in (0, 1)]; P = [r["value"] for r in R for _ in (0, 1)]; say = lambda on: answers(lab, X, P, on.repeat_interleave(2, 0), e)[:, form].argmax(1).view(n, 2); v = torch.tensor([r["v"] for r in R], device=0); base = say(torch.zeros_like(Y)); known = (base == v).all(1); gone = torch.tensor([r["gone"] for r in R], device=0)
    early = lambda r: states(lab, [q["x"] for q in r], [q["value"] for q in r], (EDIT,))[:, :, 0]; w, b = gate(early(F).flatten(0, 1), torch.tensor([q["y"] for q in F], dtype=torch.float64, device=0).flatten()); _, site, l, _, wl, bl = best; late = states(lab, [r["x"] for r in R], [r[site] for r in R], (l,))[:, :, 0]
    O = dict(known=int(known.sum()), of=n, late=f"layer {l}, {site}")
    for k, on in (("everyone", torch.ones_like(Y)), ("one pass, gate at the edit", early(R).double() @ w + b > 0), ("two passes, late gate", late.double() @ wl + bl > 0), ("told the right place", Y)):
        a = say(on); want = torch.where(Y, (v + 1) % 12, v); ok = (a == want); there = known & ~gone; O[k] = dict(target_moved_other_kept=round(float(ok[there].all(1).double().mean()), 3), target_moved=round(float(ok[Y & there[:, None]].double().mean()), 3), other_changed=round(float((~ok)[~Y & there[:, None]].double().mean()), 3), absent_untouched=round(float(ok[known & gone].all(1).double().mean()), 3)); print(f"{k:28s}", O[k], flush=True)
    return O


if __name__ == "__main__":
    lab = Lab(sys.argv[1]); E = lambda t: lab.tok.encode(t, add_special_tokens=False); d = f"{HERE}/results/selective/{short(sys.argv[1])}"; os.makedirs(d, exist_ok=True); O = dict(model=sys.argv[1], S1=trips(lab, E)); O["S2"], best = named(lab, E); O["S2, used"] = change(lab, E, best); json.dump(O, open(f"{d}/who.json", "w"), indent=1)
