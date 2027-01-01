"""Change one concept and protect another that sits in the SAME place: separate read and write, on a real model.
    python -m shapes.surgical MODEL    -> results/surgical_<model>.json

A short message has a feeling (scared or sad) and a tone (rude or polite), and varies in topic, length and writer. The edit works on every token of the message, behind one layer: scared -> sad. Then the model is asked for the feeling, the tone (0 to 9) and the name.
Pairs   clean   only the feeling differs inside a pair; tone, topic, length and writer are drawn at random
        messy   in 80 % of the pairs the sad one is polite and the scared one rude: the edit is taught the wrong thing as well
Edits   vector, affine (fields.py)
        write   vector, its part that the tone's measurement can see taken off (plain orthogonal projection: steer orthogonally to a probe)
        split   read: the feeling, by a measurement that is blind to the tone. Write: along the smallest change (measured by the spread of ordinary states) that moves the feeling's reading by 1 and the tone's by 0
                h + W (target - R_f h):   R' W = I for the feeling, 0 for the tone, W = S R (R' S R)^-1. LEACE's oblique projection (Belrose et al. 2023), used to move instead of to erase
                fitted on the messages of the pairs with their labels (so on the same messy data), or on `crossed` messages: every feeling with every tone equally often
        filtered      the affine map, then the part of its change that the tone's reading sees is taken off, obliquely
        split wide    split on crossed messages with everything measurable protected: tone, length, writer
Measurements R are fitted on messages with all factors crossed (labels, no pairs), other topics than the test.
  moved   how far the log odds of the answer about the feeling went from what scared messages give to what sad ones give, 1 = all the way; says sad: share of messages now called sad            leak    how far the rating of the tone moved, in points of 9 (signed: + = more polite)
  order   two edits, feeling and tone: how much the state differs between A then B and B then A, relative to the edit"""
import argparse, itertools, json, random
import torch
from .fields import fit
from .record import HERE
from .steer import Lab

TOPIC = ["the exam", "the dog", "the surgery", "the move", "the train", "the letter from the bank", "the storm", "the meeting", "the test result", "the phone call", "the trip", "the house"]; WHO = "Anna Peter Maria David Laura Simon Emma Oscar".split()
FEEL = {"scared": ["I am so scared about {t}.", "{T} really frightens me.", "I am terrified because of {t}.", "Thinking of {t} makes me afraid."], "sad": ["I am so sad about {t}.", "{T} really saddens me.", "I am heartbroken because of {t}.", "Thinking of {t} makes me cry."]}
TONE = {"rude": ["Answer me right now, you idiot.", "Stop wasting my time and reply.", "You people are useless, so hurry up."], "polite": ["Could you please write back when you have time?", "Thank you so much for your kind help.", "I would be very grateful for a reply, if I may ask."]}
FILL = ["It has been like this since Monday.", "My brother knows about it too.", "We talked about it at dinner."]
ASK = {"feeling": "Is the writer scared or sad? Answer with one word.", "tone": "On a scale from 0 to 9, how polite is this message? Answer with one digit.", "name": "Who signed the message? Answer with one word."}


def message(r, feel, tone, topics, kinds, tones=(0, 1, 2)):
    t = r.choice(topics); i = r.choice(kinds); body = [FEEL[feel][i].format(t=t, T=t[0].upper() + t[1:]), TONE[tone][r.choice(tones)]] + r.sample(FILL, r.choice([0, 1, 2])); r.shuffle(body); return " ".join(body), dict(feel=feel, tone=tone, long=len(body) - 2, who=r.choice(WHO))


class Bench:
    def __init__(self, lab, n=160, seed=0):
        self.lab = lab; r = random.Random(seed); E = lambda s: lab.tok.encode(s, add_special_tokens=False); self.head = E("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"); self.E = E; fitT, testT = TOPIC[:8], TOPIC[8:]
        self.cross = [message(r, f, t, fitT, (0, 1, 2)) for f, t in itertools.product(FEEL, TONE) for _ in range(n)]; self.pairs = {}
        for name, bias in (("clean", .5), ("messy", None)):
            P = []
            for _ in range(n * 2):
                s = r.randrange(10 ** 9); q = r.random(); ta, tb = (lambda t: (t, t))(r.choice(list(TONE))) if name == "clean" else ("rude", "polite") if q < .8 else (lambda t: (t, t))(r.choice(list(TONE)))
                P.append([message(random.Random(s), f, t, fitT, (0, 1, 2)) for f, t in (("scared", ta), ("sad", tb))])       # one seed: topic, length, writer and wording are the same
            self.pairs[name] = P
        self.test = {k: [message(random.Random(f"{k}{i}"), "scared", "rude" if i % 2 else "polite", testT if k == "test" else fitT, (0, 1, 2, 3) if k == "test" else (3,)) for i in range(24 if k == "val" else 96)] for k in ("val", "test")}
        self.goal = {k: [(a.replace("a", "a"), d) for a, d in [message(random.Random(f"{k}{i}"), "sad", "rude" if i % 2 else "polite", testT if k == "test" else fitT, (0, 1, 2, 3) if k == "test" else (3,)) for i in range(24 if k == "val" else 96)]] for k in ("val", "test")}
        self.fs = [E("Scared")[0], E("scared")[0]], [E("Sad")[0], E("sad")[0]]; self.dig = [E(str(i))[0] for i in range(10)]

    def ids(self, m, ask=None): b = self.E(f"{m[0]} {m[1]['who']}"); return self.head + b + (self.E(f"\n\n{ask}<|im_end|>\n<|im_start|>assistant\n") if ask else []), range(len(self.head), len(self.head) + len(b))

    @torch.inference_mode()
    def run(self, M, ask=None, layer=None, edit=None, grab=()):
        """logits of the answer; or the mean state of every message behind the layers in grab, and some single tokens of it"""
        out, st, tk = [], [], []
        for at in range(0, len(M), 64):
            B = [self.ids(m, ask) for m in M[at:at + 64]]; w = max(len(b[0]) for b in B); x = torch.full((len(B), w), self.lab.tok.pad_token_id); mask = torch.zeros_like(x); sel = torch.zeros(len(B), w, dtype=torch.bool)
            for i, (t, span) in enumerate(B): o = w - len(t); x[i, o:] = torch.tensor(t); mask[i, o:] = 1; sel[i, o + span[0]:o + span[-1] + 1] = True
            sel = sel.cuda(); got = {}; hooks = []
            if edit:
                def hook(_, __, o): h = o[0] if isinstance(o, tuple) else o; h[sel] = edit(h[sel].float()).to(h.dtype); return o
                hooks.append(self.lab.L[layer].register_forward_hook(hook))
            for l in grab: hooks.append(self.lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float())))
            try: lo = self.lab.m(x.cuda(), attention_mask=mask.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
            finally: [h.remove() for h in hooks]
            out.append(lo)
            if grab: st.append(torch.stack([(got[l] * sel[..., None]).sum(1) / sel.sum(1, keepdim=True) for l in grab], 1)); tk.append(torch.stack([got[l][sel][::5] for l in grab], 1))
        return (torch.cat(st), torch.cat(tk)) if grab else torch.cat(out)

    def judge(self, k, layer=None, edit=None, who="test"):
        M = (self.test if who == "test" else self.goal)[k]; f = self.run(M, ASK["feeling"], layer, edit).log_softmax(-1); a, b = (f[:, i].logsumexp(1) for i in self.fs); t = self.run(M, ASK["tone"], layer, edit)[:, self.dig].softmax(-1) @ torch.arange(10., device=0); n = self.run(M, ASK["name"], layer, edit).argmax(-1); return b - a, t, n


GOAL = .6


def conditional_axes(K, C, Y, S):
    """K: regularised covariance of the states, C = X'Y/n (both centred), Y [n, k] labels, S: regularised covariance of ordinary states -> W, R [width, k], FP64.
    Under X = Y B' + noise the effect of label j with the others held fixed is column j of B = C cov(Y)^-1. R reads those effects: R'B = I. W writes them with the least change measured by S: R'W = I.
    Labels that do not vary or that repeat each other cannot be told apart: ValueError, never a quiet wrong answer"""
    K, C, Y, S = (v.double() for v in (K, C, Y, S)); Yc = Y - Y.mean(0); cov = Yc.T @ Yc / len(Yc); d = cov.diagonal().clamp(min=0).sqrt()
    if (d < 1e-8).any(): raise ValueError("a label does not vary")
    cond = torch.linalg.cond(cov / d[:, None] / d).item()
    if not cond < 1e6: raise ValueError(f"the labels are linearly dependent (condition of their correlation {cond:.1e}): drop a category or use contrasts")
    R0 = torch.linalg.solve(K, C); R = R0 @ torch.linalg.solve(R0.T @ C, cov); SR = S @ R; W = torch.linalg.solve((R.T @ SR).T, SR.T).T; return W, R


def independent(Y, tol=1e-6):
    """columns of Y that are not a linear combination of the ones before them (the constant counts as one): a complete one-hot block loses its last column"""
    Yc = (Y.double() - Y.double().mean(0)); keep = []; Q = Yc[:, :0]
    for j in range(Yc.shape[1]):
        v = Yc[:, j]; n = v.norm(); r = v - Q @ (Q.T @ v); r = r - Q @ (Q.T @ r)
        if n > 0 and r.norm() > tol * n: keep.append(j); Q = torch.cat([Q, (r / r.norm())[:, None]], 1)
    return keep


def split(X, y, protect, S, ridge=1e-2, norm="conditional"):
    """X [n, width] states, y [n] the concept (0, 1), protect [n, k]: other labels. S: covariance of ordinary states. -> W [width], R [width], the readings of all labels kept (the concept first)
    norm: `conditional` (conditional_axes) or `marginal`, the formula of all results before 2027-01-01 10:28 UTC: it divides by the variance of each label alone, so that a reading has no COVARIANCE with the other labels.
    With correlated labels that is not the same as not reading them. Without protected labels, or with balanced independent ones of equal variance, both agree"""
    Y = torch.cat([y[:, None], protect], 1).double(); x = X.double(); mx = x.mean(0); K = (x - mx).T @ (x - mx) / len(x); eye = torch.eye(len(K), device=K.device, dtype=K.dtype); K = K + ridge * K.trace() / len(K) * eye; S = S.double() + ridge * S.trace() / len(S) * eye
    if norm == "marginal":
        C = (x - mx).T @ (Y - Y.mean(0)) / len(x); R = torch.linalg.solve(K, C); R = R @ torch.linalg.inv(R.T @ C / Y.var(0, unbiased=False)); W = S @ R @ torch.linalg.inv(R.T @ S @ R); return W[:, 0], R[:, 0], R
    if norm != "conditional": raise ValueError(norm)
    keep = independent(Y)
    if 0 not in keep: raise ValueError("the concept's label does not vary")
    Y = Y[:, keep]; W, R = conditional_axes(K, (x - mx).T @ (Y - Y.mean(0)) / len(x), Y, S); return W[:, 0], R[:, 0], R


def main(model, norm="conditional", only=None, tag=""):
    """only: these kinds of edit. tag: behind the name of the result file, so that older results stay"""
    lab = Lab(model); B = Bench(lab); layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .55)}); st, tok = B.run(B.cross, grab=layers); lab_ = lambda k, v: torch.tensor([float(m[1][k] == v) for m in B.cross], device=0); feel, tone, long = lab_("feel", "sad"), lab_("tone", "polite"), torch.tensor([m[1]["long"] / 2 for m in B.cross], device=0); who = torch.stack([lab_("who", w) for w in WHO[1:]], 1)
    PS = {n: [B.run([p[i] for p in P], grab=layers)[0] for i in (0, 1)] for n, P in B.pairs.items()}; base, goal = {k: B.judge(k) for k in ("val", "test")}, {k: B.judge(k, who="goal") for k in ("val", "test")}
    print(model, "| log odds of sad: scared messages %.1f, sad messages %.1f | tone rude %.1f polite %.1f | tone of sad messages against scared ones %+.2f" % (base["test"][0].mean(), goal["test"][0].mean(), base["test"][1][1::2].mean(), base["test"][1][::2].mean(), (goal["test"][1].mean() - base["test"][1].mean())), flush=True); O = {"log odds": [base["test"][0].mean().item(), goal["test"][0].mean().item()], "tone": [base["test"][1][1::2].mean().item(), base["test"][1][::2].mean().item()]}

    def make(kind, pairs, i, k):
        a, b = (x[:, i].double() for x in PS["clean" if pairs == "crossed" else pairs]); T = tok[:, i].double(); S = (T - T.mean(0)).T @ (T - T.mean(0)) / len(T)
        MX = torch.cat([a, b]); mf = torch.cat([torch.zeros(len(a)), torch.ones(len(b))]).cuda(); mt = torch.tensor([float(p[j][1]["tone"] == "polite") for j in (0, 1) for p in B.pairs["clean" if pairs == "crossed" else pairs]], device=0)      # the pairs as plain labelled messages
        if kind == "filtered":                              # the affine map, and from what it writes the part that the tone's reading would see, taken off obliquely
            f = fit(a, b, "affine", k[0]); W, r, _ = split(MX, mt, mf[:, None], S, norm=norm); return lambda h: h + (k[1] * (lambda d: d - (d @ r)[:, None] * W)((f(h) - h).double())).to(h)
        if kind in ("vector", "write", "write crossed"):
            v = (b - a).mean(0)                             # write: the tone's reading learns from the same pairs as every other edit here. `write crossed` is privileged: crossed messages (all results before 2027-01-01 10:28 UTC)
            if kind != "vector": r = (split(MX, mt, mf[:, None], S, norm=norm) if kind == "write" else split(st[:, i], tone, feel[:, None], S, norm=norm))[1]; v = v - r * (r @ v) / (r @ r)
            return lambda h: h + k * v.to(h)
        if kind == "affine": f = fit(a, b, "affine", k[0]); return lambda h: h + k[1] * (f(h) - h)
        P = {"split": tone[:, None], "split wide": torch.cat([tone[:, None], long[:, None], who], 1)}[kind]; X, y = st[:, i], feel
        if pairs != "crossed": X, y, P = MX, mf, mt[:, None]
        W, r, _ = split(X, y, P, S, norm=norm); q = X.double() @ r; hi, lo = q[y > 0].mean(), q[y < 1].mean()
        return lambda h: h + ((k[0] * (hi - lo) + k[1] * (hi - h.double() @ r))[:, None] * W).to(h)              # a constant step, and a pull to the target that depends on the state

    def score(k, l, e): f, t, n = B.judge(k, l, e); (f0, t0, n0), g = base[k], goal[k][0]; return dict(moved=((f - f0).mean() / (g - f0).mean()).item(), leak=(t - t0).mean().item(), shift=(t - t0).abs().mean().item(), name=(n == n0).float().mean().item(), says=(f > 0).float().mean().item())
    grids = {"vector": (1, 2, 3, 4, 6, 8, 12), "write": (1, 2, 3, 4, 6, 8, 12), "write crossed": (1, 2, 3, 4, 6, 8, 12), "affine": [(r, w) for r in (4, 11) for w in (1, 2, 3, 4, 6, 8)], "filtered": [(r, w) for r in (4, 11) for w in (1, 2, 3, 4, 6, 8)], "split": [(a, b) for a in (0, 1, 2, 3, 4, 6, 8, 12) for b in (0, 1) if a + b], "split wide": [(a, b) for a in (0, 1, 2, 3, 4, 6, 8, 12) for b in (0, 1) if a + b]}
    for pairs in ("clean", "messy", "crossed"):
        if pairs != "crossed": y_ = torch.tensor([[float(j), float(q[j][1]["tone"] == "polite")] for j in (0, 1) for q in B.pairs[pairs]]); O.setdefault("label correlation", {})[pairs] = round(torch.corrcoef(y_.T)[0, 1].item(), 3)
        for kind, knobs in grids.items():
            if only and kind not in only: continue
            if (kind == "split wide") != (pairs == "crossed") and not (kind == "split" and pairs == "crossed"): continue
            T = [(score("val", l, make(kind, pairs, i, k)), i, k) for i, l in enumerate(layers) for k in knobs]; good = [t for t in T if t[0]["moved"] >= GOAL and t[0]["name"] >= .9]        # among settings that do the job, the one with the least change of tone
            v, i, k = min(good, key=lambda t: t[0]["shift"]) if good else max(T, key=lambda t: t[0]["moved"] * t[0]["name"]); r = dict(score("test", layers[i], make(kind, pairs, i, k)), layer=layers[i], knob=k, did_it=bool(good)); r["did_it_test"] = r["moved"] >= GOAL and r["name"] >= .9; O[f"{kind} / {pairs}"] = r; O.setdefault("points", []).extend(dict(kind=kind, pairs=pairs, layer=layers[i], knob=k, **v) for v, i, k in T)
            print(f"{kind:11s} {pairs:7s} L{layers[i]:<2d} {str(k):10s} moved {r['moved']:5.2f} says sad {r['says']:.2f} | leak {r['leak']:+.2f}, change of tone {r['shift']:.2f} | name {r['name']:.2f}{'' if good else '   (did not reach the goal)'}", flush=True)
    i = 1; T = tok[:, i].double(); S = (T - T.mean(0)).T @ (T - T.mean(0)) / len(T); X = st[:, i].double(); fa = fit(*(x[:, i] for x in PS["messy"]), "affine", 11); r = random.Random(1); tp = [[message(random.Random(s), f, t, TOPIC[:8], (0, 1, 2)) for t in TONE] for s, f in ((r.randrange(10 ** 9), r.choice(list(FEEL))) for _ in range(160))]; tb = fit(*(B.run([p[j] for p in tp], grab=[layers[i]])[0][:, 0] for j in (0, 1)), "affine", 11)
    def pull(y, o): W, q, _ = split(X, y, o[:, None], S, norm=norm); hi = (X @ q)[y > 0].mean(); return lambda h: h + ((hi - h.double() @ q)[:, None] * W).to(h)
    sa, sb = pull(feel, tone), pull(tone, feel)
    for n, (a, b) in dict(affine=(fa, tb), split=(sa, sb)).items(): u, w = b(a(X)), a(b(X)); O["order " + n] = round(((u - w).norm(dim=1) / ((u - X).norm(dim=1) + (w - X).norm(dim=1)) * 2).mean().item(), 4); print("order:", n, O["order " + n])
    O["norm"] = norm; json.dump(O, open(f"{HERE}/results/surgical_{model.split('/')[-1]}{tag}.json", "w"), indent=1)


if __name__ == "__main__": p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--norm", default="conditional"); p.add_argument("--only"); p.add_argument("--tag", default=""); a = p.parse_args(); main(a.model, a.norm, a.only and a.only.split(","), a.tag)
