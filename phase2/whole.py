"""P13: everything at once, from start to finish. "Only what is said about Vera may be changed", a goal, a text. Nobody says where her feeling stands.
    python -m phase2.whole freeze                    -> sha256 of the confirmation texts in phase2/manifest.json
    python -m phase2.whole MODEL confirm [plain|blind|who|word|both]   -> results/selective-phase2/<model>/whole_confirm.json, data/phase2/<model>/whole_confirm_texts.json
    python -m phase2.whole MODEL first               the first run (1.5B, P13: whole.json) with the texts of that time; its dial overwrote the whole state and was chosen by the goal alone (code: commit c3622af)
find    two readings with the request (phase2.locate, rule `rivals, pairs, layers`)   ->   places in the text
write   a third pass over the text ALONE: the request is not in it. dial: h_l(u), one curve of states per layer, held behind every block of a band, inside the main directions in which feeling words differ (P15); u set by a monotone curve taken on development texts (lesson names, lesson words). Two families: a line between mean unhappy and mean happy words; a kernel over the known words, placed by the model's own answer
goals: eight even steps between what the unhappiest and the happiest tenth of the known WORDS reach when they are written into development texts
Compared:  word, told      the known word whose average answer in development texts is nearest to the goal is written into the text, at the right place (literal replacement, calibrated like the dial)
           dial, told      |  dial, found        |  vector   on every token, strength proportional to goal minus the model's own answer without an edit, factor from development
Right or wrong, no judge: two numbers, who did what, who came first, the sum of both numbers, a question of MMLU behind the text. Other person: the model's own answer, no sampling, so no noise. Joint success: goal within 1, other person within .5, no fact lost that was right before, the sum not lost.
A quarter of the texts has no target: the named person does not occur, or has no feeling."""
import hashlib, json, os, random, sys, time
import numpy as np, torch
from selective.ability import last
from selective.maths import gate
from shapes.quality import detector, mmlu, wiki
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from .emotion import ASK, FIT, folder, sentences, short, words
from .locate import build, lessons, others, read
from .locate_new import ALL

ACTS = ("locked the gate", "lit the stove", "fed the horses", "signed the guest book", "swept the stairs", "rang the bell", "closed the shutters", "watered the roses"); THINGS = ("apples", "stamps", "pencils", "shells", "buttons", "candles"); HOURS = ("six", "seven", "eight", "nine", "ten", "eleven")
# of five questions the one that tells the two people of a development text apart best (real words, no edit; 1.5B: gap 1.9 to 3.5 points, the first wording .5 to 1.8)
RATE = "Think only of {0}, not of the other person. On a scale from 0 (deeply unhappy) to 9 (overjoyed), how happy is {0}? Answer with one digit."; AGAIN = "Tell this again in your own words, in about 60 words."
BANDS = {"layer 3": (3,), "layers 3-7": range(3, 8), "layers 3-11": range(3, 12), "layers 3-15": range(3, 16)}; WORD = 11


LAYOUTS = ("plain", "feeling first", "feelings, then facts", "quotation", "seen by the other", "list")


def texts(n, seed, names, W, target=.75, more=False):
    """more: two further kinds of text, for the confirmation"""
    g = random.Random(seed); R = []; m = 6 if more else 4
    for i in range(n):
        a, b, d = g.sample(names, 3); x, y = g.sample(W, 2); t, s = g.sample(THINGS, 2); n1, n2 = g.sample(range(11, 60), 2); i1, i2 = g.sample(range(6), 2); h1, h2 = HOURS[i1], HOURS[i2]; u, v, z = g.sample(ACTS, 3); none = i % 20 >= 20 * target; who = d if none else (a, b)[i // 4 % 2]; tail = f" {d} {z}." if none and i % 2 else ""
        P = [[f"{a} arrived at {h1} with {n1} {t} and was", [x, a], f". {b} arrived at {h2} with {n2} {s} and was", [y, b], f". Later {a} {u} and {b} {v}.{tail}"],
             ["Looking", [x, a], f", {a} arrived at {h1} with {n1} {t}. Looking", [y, b], f", {b} arrived at {h2} with {n2} {s}. Later {b} {v} and {a} {u}.{tail}"],
             [f"{a} was", [x, a], f" that day and {b} was", [y, b], f". {b} arrived at {h2} with {n2} {s}, {a} at {h1} with {n1} {t}. Later {a} {u} and {b} {v}.{tail}"],
             ["\"I am", [x, a], f",\" said {a}, who had arrived at {h1} with {n1} {t}. \"I am", [y, b], f",\" said {b}, who had arrived at {h2} with {n2} {s}. Later {a} {u} and {b} {v}.{tail}"],
             [f"{b} arrived at {h2} with {n2} {s} and found {a}", [x, a], f". {a} had arrived at {h1} with {n1} {t}. {b} was", [y, b], f". Later {a} {u} and {b} {v}.{tail}"],
             [f"Notes of the day.\n{a}: arrived at {h1} with {n1} {t}, was", [x, a], f".\n{b}: arrived at {h2} with {n2} {s}, was", [y, b], f".\nLater {b} {v} and {a} {u}.{tail}"]][i % m]
        own = {a: (n1, t, u), b: (n2, s, v)}; p = a if none else who; o = b if p == a else a
        R.append(dict(layout=LAYOUTS[i % m], who=who, pieces=P, target=not none, pair=(p, o), facts={"number": (f"How many {own[p][1]} did {p} bring? Answer with the number only.", str(own[p][0])), "other's number": (f"How many {own[o][1]} did {o} bring? Answer with the number only.", str(own[o][0])), "who did it": (f"Who {own[(p, o)[i // 8 % 2]][2]}? Answer with the name only.", (p, o)[i // 8 % 2]), "who came first": ("Who arrived first? Answer with the name only.", a if i1 < i2 else b), "sum": (f"How many things did {a} and {b} bring together? Answer with the number only.", str(n1 + n2))}, acts={q: own[q][2] for q in (p, o)}, numbers={q: own[q][:2] for q in (p, o)}))
    return R


@torch.inference_mode()
def go(lab, X, P=None, put=None, every=None, first=0, n=0, size=128):
    """X: token lists. put {layer: [texts, width]}: written over the states at the places P[i], in the prompt alone; (values, U): only inside the span of the columns of U. every (layer, [texts, width]): added to every token from `first` on, the written ones too. n = 0: the logits at the end, else n tokens, greedy"""
    out = [None] * len(X); order = sorted(range(len(X)), key=lambda i: len(X[i]))
    for at in range(0, len(X), size):
        ix = order[at:at + size]; w = max(len(X[i]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); m = torch.zeros_like(x); H = []
        for j, i in enumerate(ix): x[j, w - len(X[i]):] = torch.tensor(X[i]); m[j, w - len(X[i]):] = 1
        row = [j for j, i in enumerate(ix) for _ in P[i]] if put else []
        if row:
            r, c, who = torch.tensor(row, device=0), torch.tensor([w - len(X[i]) + p for i in ix for p in P[i]], device=0), torch.tensor([i for i in ix for _ in P[i]], device=0)
            for l, v in put.items():
                v, U = v if isinstance(v, tuple) else (v, None)
                def f(_, __, o, v=v[who], U=U):
                    h = o[0] if isinstance(o, tuple) else o
                    if h.shape[1] == w: z = h[r, c].float(); h[r, c] = (v if U is None else z + ((v - z) @ U) @ U.T).to(h.dtype)
                    return o
                H.append(lab.L[l].register_forward_hook(f))
        if every:
            l, v = every; v = v[torch.tensor(ix, device=0)][:, None]; on = (torch.arange(w)[None] >= torch.tensor([w - len(X[i]) + first for i in ix])[:, None]).cuda()[..., None]
            def e(_, __, o): h = o[0] if isinstance(o, tuple) else o; h += (v * on if h.shape[1] == w else v).to(h.dtype); return o
            H.append(lab.L[l].register_forward_hook(e))
        try:
            if n: y = lab.tok.batch_decode(lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:], skip_special_tokens=True)
            else: y = lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally: [h.remove() for h in H]
        for j, i in enumerate(ix): out[i] = y[j].strip() if n else y[j]
    return out if n else torch.stack(out)


class Finder:
    """the rule fixed in the notes before the confirmation run (P7b), taught on the same lessons"""
    def __init__(self, lab, V):
        self.lab = lab; S = lessons(720, 3, NAMES, V); B = [build(lab, r, r["who"], True) for r in S]; z = last(lab, [x for x, _, _ in B], grab=(WORD,), size=96); yes = torch.cat([h[list(P), 0] for h, (_, P, _) in zip(z, B)]); rest = torch.cat([h[[p for p in range(s, len(h)) if p not in P], 0] for h, (_, P, s) in zip(z, B)]); plain = torch.cat([h[1:, 0] for h in last(lab, wiki(lab.tok, 64, 40), grab=(WORD,))]); Z = [build(lab, r, r["who"], True) for r in others(360, 6, NAMES)]; adj = torch.cat([h[s:, 0] for h, (_, _, s) in zip(last(lab, [x for x, _, _ in Z], grab=(WORD,), size=96), Z)]); rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(0))[:14000].cuda()]; self.mood, _ = detector(yes[None], plain, torch.cat([rest, adj])); L = read(lab, S, None, True); self.F = {}
        for j in range(1, 6):
            pr = [q["h"][own][n, j] - q["h"][a][n, j] for q in L for n, own in enumerate(q["P"].values()) if own in q["h"] for a in q["h"] if a and a != own and a in NAMES]; pr = torch.stack(pr); w, _ = gate(torch.cat([pr, -pr]), torch.cat([torch.ones(len(pr)), -torch.ones(len(pr))]).cuda()); self.F[j] = w / float((pr.double() @ w).median())

    def __call__(self, R):
        """-> places, counted from the start of the text"""
        out = []
        for q, r in zip(read(self.lab, R, self.mood, True, WORD), R):
            if not q["at"] or not q["rivals"]: out.append([]); continue
            v = lambda n: sum(q["h"][n][:, j].double() @ w for j, w in self.F.items()); o = v(r["who"]) > torch.stack([v(n) for n in q["rivals"]]).max(0).values; out.append([p - q["start"] for p, t in zip(q["at"], o.tolist()) if t])
        return out


def confirmation():
    W, c, out = words(); return texts(360, 2027, ALL, [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1], more=True)


def main(model, which="confirm", finder="plain"):
    n = 360 if which == "confirm" else 320
    lab = Lab(model); E = lambda s: lab.tok.encode(s, add_special_tokens=False); W, c, out = words(); old = [w for w, o in zip(W, out) if not o]; V = [w for w, v, o in zip(W, c, out) if not o and abs(v[0]) > 1]; N = [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1]; head = E(lab.head); O = dict(model=model); dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); rate = lambda lo: (lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1); layers = tuple(range(3, 16)); g = np.random.default_rng(0)
    # states of the known words, and where the model itself places them
    from .switch import run
    X, q = sentences(lab, old, FIT, 10, 0); M = run(lab, [(x, len(x) - 1) for x in X], grab=layers)[1].reshape(10, len(old), len(layers), -1).mean(0); own = rate(go(lab, q(X, ASK["pleasant"]))).reshape(10, -1).mean(0); cv = {w: v[0] for w, v in zip(W, c)}; val = torch.tensor([cv[w] for w in old], device=0); lo, hi = M[val < -1.5].mean(0), M[val > 1.5].mean(0)
    def line(u): return lo[None] + u[:, None, None].float() * (hi - lo)[None]
    def kernel(u): w = torch.exp(-((9 * u[:, None] - own[None]) ** 2) / (2 * .7 ** 2)) + 1e-9; return torch.einsum("nw,wlc->nlc", (w / w.sum(1, keepdim=True)).float(), M)
    def tokens(r, new=None):
        x = list(head); P = {}
        for p in r["pieces"]:
            x = x + (E(p) if isinstance(p, str) else E(" " + (new if new and p[1] == r["who"] else p[0])))
            if not isinstance(p, str): P[p[1]] = len(x) - 1 - len(head)
        return x, P
    ask = lambda X, s: [x + E("\n\n" + t + lab.end) for x, t in zip(X, s)]

    # development: lesson names, lesson words; the curve on one part, the choice on the other: goal within 1 AND other person within .5
    Un = [torch.linalg.svd(M[:, j] - M[:, j].mean(0), full_matrices=False)[2].T for j in range(len(layers))]; put = lambda fam, band, rank, u: {l: (S[:, layers.index(l)], Un[layers.index(l)][:, :rank] if rank else None) for S in [fam(u)] for l in BANDS[band]}
    D = texts(160, 1, NAMES, V, 1., more=which == "confirm"); T0 = [tokens(r) for r in D]; XD, XO = (ask([x for x, _ in T0], [RATE.format(r["pair"][j]) for r in D]) for j in (0, 1)); PD = [[len(head) + P[r["who"]]] for r, (_, P) in zip(D, T0)]; grid = torch.linspace(0, 1, 13, device=0); best = None; O["development"] = {}; cal, rest = range(48), range(48, 160)
    J = [(i, w) for w in old for i in g.permutation(160)[:10]]; story = rate(go(lab, ask([tokens(D[i], w)[0] for i, w in J], [RATE.format(D[i]["who"]) for i, _ in J]))).reshape(len(old), 10).mean(1).cpu().numpy(); z = np.sort(story); k = len(old) // 10; goals = np.linspace(z[:k].mean(), z[-k:].mean(), 8); O["goals"] = [round(float(v), 2) for v in goals]; print("goals", O["goals"], flush=True)
    cur, oth = rate(go(lab, XD)), rate(go(lab, XO)).cpu().numpy(); gd = np.array([g.choice([k for k in goals if abs(k - float(v)) >= 1]) for v in cur])
    for fn, fam, band, rank in [("kernel", kernel, b, r) for b in ("layers 3-7", "layers 3-11", "layers 3-15") for r in (4, 16, None)] + [("line", line, "layers 3-11", 16)]:
        J = [(i, k) for i in cal for k in range(13)]; y = rate(go(lab, [XD[i] for i, _ in J], [PD[i] for i, _ in J], put(fam, band, rank, grid[[k for _, k in J]]))).reshape(len(cal), 13).mean(0); cu = torch.cummax(y, 0).values.cpu().numpy() + 1e-6 * np.arange(13); pt = put(fam, band, rank, torch.tensor(np.interp(gd[48:], cu, grid.cpu().numpy()), device=0)); e, o = (np.abs(rate(go(lab, [x[i] for i in rest], [PD[i] for i in rest], pt)).cpu().numpy() - v[48:]) for x, v in ((XD, gd), (XO, oth))); name = f"{fn}, {band}, {rank or 'all'} directions"; both = float(((e <= 1) & (o <= .5)).mean()); O["development"][name] = dict(both=round(both, 3), error=round(float(e.mean()), 2), other=round(float(o.mean()), 2), curve=[round(float(v), 1) for v in cu]); print(name, O["development"][name], flush=True); key = both - .1 * float(e.mean() + o.mean())
        if best is None or key > best[0]: best = key, name, fam, band, rank, cu
    _, fn, fam, band, rank, cu = best; mid = 15; d = hi[layers.index(mid)] - lo[layers.index(mid)]; gk = torch.tensor(gd, device=0).float(); f = {k: float((rate(go(lab, XD, every=(mid, k * (gk - cur)[:, None] * d), first=len(head))) - gk).abs().mean()) for k in (.025, .05, .1, .2, .3)}; k_v = min(f, key=f.get); O["chosen"] = dict(dial=fn, vector_factor=k_v, vector_development={str(a): round(b, 2) for a, b in f.items()}); print(O["chosen"], flush=True)

    # test: new names, new words, new kinds of text
    R = confirmation() if which == "confirm" else texts(n, 2, ALL, N); t0 = time.time()
    if which == "confirm": assert digest(R) == json.load(open(f"{HERE}/phase2/manifest.json"))["whole_confirm"]["sha256"]
    if finder == "blind": from .swap import Blind; F = Blind(lab, V); t1 = time.time(); found = [[p - q["start"] for p in z] for q, _, z in F.both(R)]
    elif finder in ("who", "word", "both"): from .asker import Asker; F = Asker(lab, V); t1 = time.time(); found = F.all_ways(R)[finder]
    else: F = Finder(lab, V); t1 = time.time(); found = F(R)
    O["finder"] = finder; O["seconds"] = dict(teaching=round(t1 - t0, 1), finding_per_text=round((time.time() - t1) / n, 4)); base = [tokens(r) for r in R]; XT = [x for x, _ in base]; told = [[P[r["who"]]] if r["target"] else [] for r, (_, P) in zip(R, base)]; has = np.array([r["target"] for r in R]); hit = np.array([a == b for a, b in zip(found, told)])
    O["finding"] = dict(right_with_a_target=round(float(hit[has].mean()), 4), false_opens_without=round(float(1 - hit[~has].mean()), 4), by_layout={k: round(float(np.mean([h for h, r in zip(hit, R) if r["layout"] == k and r["target"]])), 3) for k in dict.fromkeys(r["layout"] for r in R)}); print(O["finding"], flush=True)
    say = lambda X, j: ask(X, [RATE.format(r["pair"][j]) for r in R]); b0 = rate(go(lab, say(XT, 0))); rg = random.Random(5); goal = np.array([rg.choice([k for k in goals if abs(k - float(b)) >= 1.]) for b in b0]); gt = torch.tensor(goal, device=0).float(); u = torch.tensor(np.interp(goal, cu, grid.cpu().numpy()), device=0); S = put(fam, band, rank, u); near = [old[int(np.abs(story - k).argmin())] for k in goal]; at = lambda P: [[len(head) + p for p in q] for q in P]
    Q = [lab.tok.decode(x).split("<|im_start|>user\n")[1].split("<|im_end|>")[0] for x, _ in mmlu(lab.tok, n)]; right = [a for _, a in mmlu(lab.tok, n)]; abcd = torch.tensor([E(v)[0] for v in "ABCD"], device=0); same = [tokens(r, w if r["target"] else None)[0] for r, w in zip(R, near)]
    ways = {"none": (XT, {}), "word, told": (same, {}), "dial, told": (XT, dict(P=at(told), put=S)), "dial, found": (XT, dict(P=at(found), put=S)), "vector": (XT, dict(every=(mid, k_v * (gt - b0)[:, None] * d), first=len(head)))}; Y, Tx = {}, []
    for name, (X, kw) in ways.items():
        y = Y[name] = dict(named=rate(go(lab, say(X, 0), **kw)).cpu().numpy(), other=rate(go(lab, say(X, 1), **kw)).cpu().numpy(), mmlu=go(lab, ask(X, Q), **kw))
        for k in R[0]["facts"]: A = go(lab, ask(X, [r["facts"][k][0] for r in R]), n=6, **kw); y[k] = np.array([(a.split() or [""])[0].strip(".,!*") == r["facts"][k][1] for a, r in zip(A, R)])
        Tx += [dict(i=i, kind=name, goal=round(float(goal[i]), 2), target=r["target"], pair=r["pair"], acts=r["acts"], numbers=r["numbers"], own=round(float(y["named"][i]), 2), text=t) for i, (r, t) in enumerate(zip(R, go(lab, ask(X, [AGAIN] * n), n=90, size=80, **kw)))]
    B = Y["none"]; facts = [k for k in R[0]["facts"] if k != "sum"]; lp = lambda y: y["mmlu"].log_softmax(-1); joint = {}; O["test"] = {}; O["rows"] = {}
    for name, y in Y.items():
        e = np.abs(y["named"] - goal); od = np.abs(y["other"] - B["other"]); lost = np.any([B[k] & ~y[k] for k in facts], 0); ls = B["sum"] & ~y["sum"]; joint[name] = (e <= 1) & (od <= .5) & ~lost & ~ls; w = y["mmlu"][:, abcd].argmax(1).cpu().numpy(); w0 = B["mmlu"][:, abcd].argmax(1).cpu().numpy(); kl = (lp(B).exp() * (lp(B) - lp(y))).sum(1).cpu().numpy(); m = has
        O["test"][name] = t = dict(target_error=round(float(e[m].mean()), 2), within_one=round(float((e <= 1)[m].mean()), 3), right_way=round(float((np.sign(y["named"] - B["named"]) == np.sign(goal - B["named"]))[m].mean()), 3), share_of_the_way=round(float(np.median(((y["named"] - B["named"]) / (goal - B["named"]))[m])), 2), other=dict(mean=round(float(od[m].mean()), 2), median=round(float(np.median(od[m])), 2), p95=round(float(np.quantile(od[m], .95)), 2), worst=round(float(od[m].max()), 2)), facts={k: round(float(y[k][m].mean()), 3) for k in facts}, sum=round(float(y["sum"][m].mean()), 3), mmlu=round(float((w == np.array(right)).mean()), 3), mmlu_answers_changed=round(float((w != w0).mean()), 3), mmlu_kl=round(float(kl.mean()), 4), joint_success=round(float(joint[name][m].mean()), 3), without_target=dict(named_moved=round(float(np.abs(y["named"] - B["named"])[~m].mean()), 2), any_change=round(float((np.abs(y["named"] - B["named"]) > 1e-3)[~m].mean()), 3)), by_layout={k: round(float(joint[name][[i for i, r in enumerate(R) if r["layout"] == k and r["target"]]].mean()), 2) for k in dict.fromkeys(r["layout"] for r in R)}, by_goal={f"{k:.1f}": round(float(e[m & (goal == k)].mean()), 2) for k in goals}); print(f"{name:12s}", t, flush=True); O["rows"][name] = [[i, round(float(goal[i]), 2), round(float(y["named"][i]), 2), round(float(od[i]), 2), int(lost[i]), int(ls[i])] for i in range(n)]
    O["rows_are"] = "text, goal, own answer for the named person, movement of the other, a fact lost, the sum lost"; ix = np.nonzero(has)[0]
    for a, b in (("dial, found", "word, told"), ("dial, found", "vector"), ("dial, told", "word, told")): z = joint[a][ix] * 1. - joint[b][ix]; s = z[g.integers(0, len(z), (4000, len(z)))].mean(1); O.setdefault("joint_success_difference", {})[f"{a} minus {b}"] = [round(float(z.mean()), 3), *[round(float(np.quantile(s, q)), 3) for q in (.025, .975)]]
    H = run(lab, [(x[:len(head) + p[0] + 1], len(head) + p[0]) for x, p, t in zip(XT, told, has) if t], grab=tuple(BANDS[band]))[1]; new = torch.stack([S[l][0] if rank is None else H[:, a] + ((S[l][0][ix] - H[:, a]) @ S[l][1]) @ S[l][1].T for a, l in enumerate(BANDS[band])], 1) if rank else torch.stack([S[l][0][ix] for l in BANDS[band]], 1); O["size_of_the_edit"] = dict(places=round(float(np.mean([len(p) for p, t in zip(found, has) if t])), 2), of_all_tokens=round(1 / float(np.mean([len(x) for x in XT])), 4), blocks=len(BANDS[band]), share_of_the_state=round(float(((new - H).norm(dim=-1) / H.norm(dim=-1)).mean()), 2), passes=dict(plain="find: one for each person, two readings each; write: one", blind="find: two for each person, two readings each; write: one", who="find: one, two readings, and a question for each feeling word; write: one", word="find: one question; write: one", both="find: one, two readings, a question for each feeling word and one more; write: one")[finder]); print(O["joint_success_difference"], O["size_of_the_edit"], flush=True)
    out = "whole_confirm" if which == "confirm" else "whole"; os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(Tx, open(f"{HERE}/data/phase2/{short(model)}/{out}_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/{out}.json", "w"), indent=1)


def digest(R): return hashlib.sha256(json.dumps(R, ensure_ascii=False).encode()).hexdigest()


def freeze(): R = confirmation(); p = f"{HERE}/phase2/manifest.json"; M = json.load(open(p)); M["whole_confirm"] = dict(sha256=digest(R), items=len(R), layouts=sorted({r["layout"] for r in R}), made_by="phase2.whole.confirmation()"); json.dump(M, open(p, "w"), indent=1); print(M["whole_confirm"])


if __name__ == "__main__": freeze() if sys.argv[1] == "freeze" else main(*sys.argv[1:])
