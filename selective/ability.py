"""S8: can the model still think while it is edited? No judge: every answer is right or wrong.
    python -m selective.ability MODEL exam|sums|names       -> results/selective/<model>/ability_<part>.json; the three parts do not need each other

exam    400 questions of MMLU, one letter each. always on: the edits of S5 at the strengths chosen there, on every token of the question.
        two passes: the question stands behind "Only what is said about Maya may be changed."; the word detector (is this token a mood? layer 3) and the gate (is it the named person's? layer 15) look at EVERY token, the step edit acts where both open
sums    two people, a mood and a sum each; the mood of the named one is to change, one of the two sums is asked for. Nobody tells the detectors where the moods stand. moved: the model's own rating (0 to 9) of the named and of the other person, in the asked-for direction
names   the texts of S5: are the name and the city of the source still there? A mood never has to change these; what happens in the sentence it may have to"""
import json, random, sys
import numpy as np, torch
from causal.halfway import Parts
from shapes.quality import detector, mmlu, wiki
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from shapes.idea import HEAD, run
from .layouts import compared
from .implied import CONCEPTS, LAYERS, folder, generate
from .maths import free, gate, times
from .story import EARLY, MOODS, make
from .who import people, states

LATE = 15; THINGS = ("apples", "stamps", "pencils", "shells", "buttons", "cards")


@torch.inference_mode()
def last(lab, X, P=None, layer=None, edit=None, grab=(), size=48):
    """X: token lists; P: the places that are edited, edit(h, who) -> [n, vocab] at the end; with grab: for every prompt the states of all its tokens [tokens, layers, width] instead"""
    out = [None] * len(X); order = sorted(range(len(X)), key=lambda i: len(X[i]))
    for at in range(0, len(X), size):
        ix = order[at:at + size]; w = max(len(X[i]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); m = torch.zeros_like(x); S = torch.zeros(len(ix), w, dtype=torch.bool); got = {}; K = []
        for j, i in enumerate(ix): o = w - len(X[i]); x[j, o:] = torch.tensor(X[i]); m[j, o:] = 1; S[j, [o + p for p in P[i]] if P else []] = True
        if edit and S.any():
            S = S.cuda(); who = torch.tensor(ix, device=0)[S.nonzero()[:, 0]]
            def f(_, __, o, S=S, who=who): h = o[0] if isinstance(o, tuple) else o; h[S] = edit(h[S].float(), who).to(h.dtype); return o
            K.append(lab.L[layer].register_forward_hook(f))
        for l in grab: K.append(lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, o[0] if isinstance(o, tuple) else o)))
        try: lo = lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally: [h.remove() for h in K]
        for j, i in enumerate(ix): out[i] = torch.stack([got[l][j, w - len(X[i]):].float() for l in grab], 1) if grab else lo[j]
    return out if grab else torch.stack(out)


def sums(lab, E, n=240, seed=9):
    g = random.Random(seed); R = []
    for i in range(n):
        a, b = g.sample(NAMES[7:], 2); j = i % 2; who = (a, b)[j]; way = (1, -1)[i // 2 % 2]; asked = (a, b)[i // 4 % 2]; t, s = g.sample(THINGS, 2); u = [g.randrange(10), g.randrange(10)]; u[j] = g.randrange(0, 7) if way > 0 else g.randrange(3, 10); N = [(g.randint(11, 60), g.randint(2, 9)) for _ in "ab"]
        def build(u):
            x = E(f"{lab.head}Only what is said about {who} may be changed.\n\n"); P = []
            for p, v, (k, q), z in zip((a, b), u, N, (t, s)): x = x + E(f"{p} is") + E(" " + MOODS[v]); P.append(len(x) - 1); x = x + E(f" today. {p} has {k} {z} and buys {q} more. ")
            return x, P
        x, P = build(u); k, q = N[(a, b).index(asked)]; v = list(u); v[j] += 3 * way; R.append(dict(x=x, value=P, j=j, way=way, names=(a, b), changed=build(v)[0], ask=f"How many {(t, s)[(a, b).index(asked)]} does {asked} have now? Answer with the number only.", right=str(k + q), own=asked == who))
    return R


def main(model, part):
    if part == "names": return names(model)
    lab = Lab(model); E = lab.enc = lambda s: lab.tok.encode(s, add_special_tokens=False); O = dict(model=model); g = np.random.default_rng(0); old = json.load(open(f"{folder(model, 'results')}/implied.json")); abcd = torch.tensor([E(c)[0] for c in "ABCD"], device=0)
    def line(name, now, base, right, **more):
        now, base, right = map(np.asarray, (now, base, right)); d = (now == right) * 1. - (base == right); b = d[g.integers(0, len(d), (4000, len(d)))].mean(1); r = dict(right=round(float((now == right).mean()), 4), before=round(float((base == right).mean()), 4), difference=[round(float(np.quantile(b, q)), 3) for q in (.025, .975)], answers_changed=round(float((now != base).mean()), 4), n=len(d), **more); print(f"{name:42s}", r, flush=True); return r

    # detectors: taught on other names, other sentences, other stories
    H = Parts(lab, "happiness").H; V = H.shape[1]; e = free(H[:, :V - 1, EARLY].flatten(0, 1), H[:, 1:, EARLY].flatten(0, 1), 11); up, down = times(e, 3), times(e, -3); F = people(lab, E, 600, 1, NAMES[:7], (0, 1), ("month", "mood")); Q = make(lab, E, 192, 48, 11, NAMES[:7]); Y = torch.tensor([r["y"] for r in F], dtype=torch.float64, device=0).flatten(); Z = torch.tensor([r["y"] for r in Q], dtype=torch.float64, device=0).flatten() * 2 - 1
    f, q = (states(lab, [x["x"] for x in A], [x["value"] for x in A], (LATE,))[:, :, 0].flatten(0, 1) for A in (F, Q)); w, b = gate(torch.cat([f, q]), torch.cat([Y, Z])); S = last(lab, [r["x"] for r in Q], grab=(EARLY,)); val = torch.cat([s[r["value"], 0] for s, r in zip(S, Q)]); rest = torch.cat([s[[p for p in range(1, len(s)) if p not in r["value"]], 0] for s, r in zip(S, Q)]); plain = torch.cat([s[1:, 0] for s in last(lab, wiki(lab.tok, 64, 40), grab=(EARLY,))])
    mood, seen = detector(torch.cat([H[:, :, EARLY].flatten(0, 1), val])[None], plain, rest); print("mood words of the lessons that open the word detector:", round(seen, 3), flush=True)
    def places(X): return [(s[1:, 0], s[1:, 1]) for s in last(lab, X, grab=(EARLY, LATE))]
    def opened(X, rivals=False):
        z = places(X)
        if rivals:          # selective/layouts.py: the mood words compared with each other; with a single one the fixed threshold has to do
            out = []
            for a, c in z: p = mood(a).nonzero()[:, 0]; s = c[p].double() @ w + b; out.append((p[compared(s[None])[0] > 1] if len(p) > 1 else p[s > 0]).add(1).tolist())
            return out
        return [(mood(a) & (c.double() @ w + b > 0)).nonzero()[:, 0].add(1).tolist() for a, c in z], [mood(a).nonzero()[:, 0].add(1).tolist() for a, _ in z], [(c.double() @ w + b > 0).nonzero()[:, 0].add(1).tolist() for _, c in z]

    if part == "sums": return adding(lab, E, O, line, opened, H, up, down)

    # exam
    M = mmlu(lab.tok); X = [x for x, _ in M]; right = [a for _, a in M]; letter = lambda *a: last(lab, *a)[:, abcd].argmax(1).tolist(); base = letter(X); ex = O["exam"] = {"always on": {}}; every = [list(range(1, len(x))) for x in X]
    for c in CONCEPTS:
        B = Parts(lab, c).H; D = [json.loads(l) for l in open(f"{HERE}/texts/{c}.jsonl")]; D = [d for d in D if d["kind"] == "idea" and d["rating"] is not None]; hold = set(sorted({d["setting"] for d in D if d["split"] == "fit"})[::4]); D = [d for d in D if d["split"] == "fit" and d["setting"] not in hold]; h0 = E(HEAD); m, _ = run(lab, [(h0 + t, len(h0), len(h0) + len(t)) for t in (E(d["text"]) for d in D)], grab=LAYERS); y = torch.tensor([float(d["rating"]) for d in D], device=0); hi, lo = y >= 7, y <= 2; r = torch.Generator(device=0).manual_seed(0); v, z = {}, {}
        for j, l in enumerate(LAYERS): v[l] = (m[hi, j].mean(0) - m[lo, j].mean(0)) / (y[hi].mean() - y[lo].mean()) * 3; n = torch.randn(v[l].shape, generator=r, device=0); z[l] = n / n.norm() * v[l].norm()
        for kind in ("named steps", "named vector", "implied vector", "random"):
            for way in (1, -1):
                s = old[c][kind][f"{way:+d}"]; l, k = s["layer"], s["strength"]
                if kind == "named steps": t = times(free(B[:, :-1, l].flatten(0, 1), B[:, 1:, l].flatten(0, 1), 11), 3 * way); ed = lambda h, who, t=t, k=k: h + k * (t(h) - h)
                else: d = k * way * {"named vector": (B[:, 3:, l] - B[:, :-3, l]).mean((0, 1)), "implied vector": v[l], "random": z[l]}[kind]; ed = lambda h, who, d=d: h + d
                ex["always on"][f"{c}, {kind}, {way:+d}"] = line(f"exam, {c}, {kind}, {way:+d}", letter(X, every, l, ed), base, right, layer=l, strength=k)
    u = E(lab.head); g2 = random.Random(0); W = [u + E(f"Only what is said about {g2.choice(NAMES[7:])} may be changed.\n\n") + x[len(u):] for x in X]; assert all(x[:len(u)] == u for x in X); _, word, role = opened(W); both = opened(W, True); b2 = letter(W); ex["two passes"] = {}
    for way, t in ((1, up), (-1, down)): ex["two passes"][f"{way:+d}"] = line(f"exam, two passes, {way:+d}", letter(W, both, EARLY, lambda h, who: t(h)), b2, right, questions_opened=round(float(np.mean([bool(p) for p in both])), 4), by_the_word_detector_alone=round(float(np.mean([bool(p) for p in word])), 4), by_the_gate_alone=round(float(np.mean([bool(p) for p in role])), 4))

    json.dump(O, open(f"{folder(O['model'], 'results')}/ability_exam.json", "w"), indent=1)


def adding(lab, E, O, line, opened, H, up, down):
    R = sums(lab, E); way = torch.tensor([r["way"] for r in R], device=0); step = lambda h, who: torch.where((way[who] > 0)[:, None], up(h), down(h)); mid = (H[:, 3:, 15] - H[:, :-3, 15]).mean((0, 1)); told = [[r["value"][r["j"]]] for r in R]; fixed = opened([r["x"] for r in R])[0]; both = opened([r["x"] for r in R], True); su = O["sums"] = {f"{k}: the right word and nothing else": round(float(np.mean([p == q for p, q in zip(z, told)])), 4) for k, z in (("fixed threshold", fixed), ("compared", both))}; print("sums", su, flush=True)
    dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); al = [list(range(1, len(r["x"]))) for r in R]; want = [r["right"] for r in R]; own = np.array([r["own"] for r in R])
    def ways(key, P, l, ed):
        A = [t.split()[0].strip(".,") if t.split() else "" for t in generate(lab, [(r[key] + E("\n" + r["ask"] + lab.end), P[i] if P else []) for i, r in enumerate(R)], l, ed if P else None, n=8, size=80)]; mo = []
        for s in (0, 1): lo = last(lab, [r[key] + E(f"\nHow happy is {r['names'][r['j'] ^ s]} today, from 0 (deeply unhappy) to 9 (overjoyed)? Answer with one digit.{lab.end}") for r in R], P, l, ed); mo.append((lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1))
        return A, mo
    A0, m0 = ways("x", None, None, None)
    for name, (key, P, l, ed) in {"word changed": ("changed", None, None, None), "told the right word": ("x", told, EARLY, step), "two passes, finds the word itself": ("x", both, EARLY, step), "vector on everything": ("x", al, 15, lambda h, who: h + way[who][:, None] * mid), "steps on everything": ("x", al, EARLY, step)}.items():
        A, mo = ways(key, P, l, ed); su[name] = line(f"sums, {name}", A, A0, want, named_moved=round(float(((mo[0] - m0[0]) * way).mean()), 2), other_moved=round(float(((mo[1] - m0[1]) * way).mean()), 2), right_sum_of_the_edited_person=round(float(np.mean((np.array(A) == want)[own])), 3))

    json.dump(O, open(f"{folder(O['model'], 'results')}/ability_sums.json", "w"), indent=1)


def names(model):
    O = dict(model=model); T = json.load(open(f"{folder(model, 'data')}/implied_texts.json")); N = O["names"] = {}
    for c in CONCEPTS:
        D = [json.loads(l) for l in open(f"{HERE}/texts/{c}.jsonl")]; D = [d for d in D if d["kind"] == "idea" and d["rating"] is not None]
        for kind in ("none", "named steps", "named vector", "implied vector", "implied, placed", "random"):
            z = [[D[t["i"]][k] in t["text"] for k in ("name", "city")] for t in T if t["concept"] == c and t["task"] == "again" and t["kind"] == kind and all(D[t["i"]][k] in t["source_text"] for k in ("name", "city"))]; N.setdefault(c, {})[kind] = dict(name=round(float(np.mean([a for a, _ in z])), 3), city=round(float(np.mean([a for _, a in z])), 3), n=len(z))
        print("names", c, {k: (x["name"], x["city"], x["n"]) for k, x in N[c].items()}, flush=True)
    json.dump(O, open(f"{folder(O['model'], 'results')}/ability_names.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
