"""A detector for the IDEA, not the words, and edits behind it.
    python -m shapes.idea MODEL [--concepts happiness,...]     -> results/idea_<model>.json     (needs texts/, see texts.py)

Every sentence stands in a chat message, a question behind it. Its state: the mean over its tokens behind one layer. Fitted on sentences from ten settings (a diary, a novel, ...), tested on six others (a fairy tale, a hospital record, ...).
1. DETECT. A linear readout: does the sentence say anything about the concept? Taught with more and more kinds of sentence (texts.py):
     words      free sentences with a word of the list, against neutral ones and Wikipedia
     + senses   and against the same words where they mean something else
     + others   and with the meaning said in other words
     + ideas    and with the meaning shown, not named
     all        and against sentences made the same way for OTHER concepts that say nothing about this one (texts/across.jsonl, read by Nano)
     list       no model: is a word of the list in it?           templates   the detector of quality.py (one token, taught on templates): does it open anywhere in the sentence?
   auc: a sentence of this kind against the negatives of the test (neutral and other senses). open: share let through when 2 % of the negatives for fitting are (for `other` and `neutral` that should be little)
   foreign: does it know the concept, or only the manner in which such sentences were written? Share let through of the sentences made for other concepts that say nothing about this one; `unmet`: for each other concept by a detector
   that had no sentence of that concept among its examples; `says`: share let through of those which do say something about it by the way (they count neither way in the lessons)
   The layer is chosen by cross-validation over the settings for fitting, never by the test. `hand`: the hand-written sentences of senses.py.
2. READ. How much of it? Ridge from the state to the rating that Nano gave. Taught on sentences with the WORDS only, on the ideas only, or on all: does the axis of the words carry over to sentences without them? (rank correlation with Nano's rating)
   names: an axis made without any sentence about the concept: names.py's map predicts the states of the listed words from their embeddings, the axis is their line, read with the spread of ordinary and unlabelled states taken out
3. EDIT, in sentences of the test rated low: up to where high ones are. moved: share of the way in the model's own rating; kept: name and city still answered as before; clean: moved, counting only sentences that kept both.
     template   the affine field of steer.py, fitted on the templates' words         vector    mean of high minus mean of low free sentences          read+write   the smallest change that brings the reading to the target
     names       predicted states of the upper third of the list minus those of the lower third
   Gates: always on; `word` (templates' detector, token by token); `idea` (this detector: the whole message is read first, then edited, so it takes two passes);
          `so far` (one pass: at every token the same kind of detector, at the layer of the edit, sees the mean of the tokens up to here)
   cost: MMLU answers and Wikipedia (as in quality.py), every prompt one message; leak: how far the rating question's answer moves for sentences that do not mean the concept (other senses, neutral, foreign)"""
import argparse, json, os
import numpy as np, torch
from .concepts import BY_NAME
from .fields import fit
from .lens import LEN
from .quality import General, detector, forward
from .record import HERE
from .senses import OTHER, SAME
from .steer import Bench, Lab
from .texts import SETTING, WHAT

HEAD = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"; END = "<|im_end|>\n<|im_start|>assistant\n"; DEPTH = (.1, .25, .4, .55, .7)
ASK = ["On a scale from 0 to 9, {} Answer with one digit.", "What is the person's name? Answer with one word.", "Which city is mentioned? Answer with one word."]
TEACH = {"words": (("real",), ("neutral",)), "+ senses": (("real",), ("neutral", "other")), "+ others": (("real", "synonym"), ("neutral", "other")), "+ ideas": (("real", "synonym", "idea"), ("neutral", "other")), "all": (("real", "synonym", "idea"), ("neutral", "other", "foreign"))}


@torch.inference_mode()
def run(lab, X, layer=None, edit=None, grab=(), tokens=False, batch=48):
    """X: [(ids, first, last + 1 of the sentence)] -> logits of the next token [n, vocab], or with `grab` the mean states [n, layers, width] and, if asked, all token states. edit(h, which sentence) on every token of the sentences"""
    order = sorted(range(len(X)), key=lambda i: len(X[i][0])); lo = mean = None; tok = [None] * len(X)
    for at in range(0, len(X), batch):
        ix = order[at:at + batch]; w = max(len(X[i][0]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); mask = torch.zeros_like(x); sel = torch.zeros(len(ix), w, dtype=torch.bool)
        for j, i in enumerate(ix): t, a, b = X[i]; o = w - len(t); x[j, o:] = torch.tensor(t); mask[j, o:] = 1; sel[j, o + a:o + b] = True
        sel = sel.cuda(); who = torch.tensor(ix, device=0)[sel.nonzero()[:, 0]]; got = {}; hooks = []
        if edit:
            def hook(_, __, o): h = o[0] if isinstance(o, tuple) else o; h[sel] = edit(h[sel].float(), who).to(h.dtype); return o
            hooks.append(lab.L[layer].register_forward_hook(hook))
        for l in grab: hooks.append(lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float())))
        try: r = lab.m(x.cuda(), attention_mask=mask.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally: [h.remove() for h in hooks]
        if grab:
            m = torch.stack([(got[l] * sel[..., None]).sum(1) / sel.sum(1, keepdim=True) for l in grab], 1)
            if mean is None: mean = torch.zeros(len(X), *m.shape[1:], device=0)
            mean[ix] = m
            if tokens:
                for j, i in enumerate(ix): tok[i] = torch.stack([got[l][j][sel[j]] for l in grab]).half().cpu()
        else:
            if lo is None: lo = torch.zeros(len(X), r.shape[1], device=0)
            lo[ix] = r
    return (mean, tok) if grab else lo


def ridge(X, y, lam, w=None):
    """weighted ridge in the dual; X [n, width] -> score(h)"""
    X, y = X.double(), y.double(); w = torch.ones_like(y) if w is None else w.double(); w = w / w.sum(); mx, my = w @ X, w @ y; s = w.sqrt()[:, None]; x = (X - mx) * s; K = x @ x.T; a = torch.linalg.solve(K + lam * K.trace() / len(K) * torch.eye(len(K), device=K.device, dtype=K.dtype), (y - my)[:, None] * s); W = (x.T @ a)[:, 0]
    f = lambda h: (h.double() - mx) @ W + my; f.W = W; return f


def auc(p, n): return float((p[:, None] > n).double().mean() + .5 * (p[:, None] == n).double().mean()) if len(p) and len(n) else float("nan")


def rank(a, b): from scipy.stats import spearmanr; return float(spearmanr(a.cpu(), b.cpu())[0])


LAMS = (.03, .3, 3, 30)


class Sentences:
    def __init__(self, lab, c, wiki):
        self.D = [json.loads(l) for l in open(f"{HERE}/texts/{c}.jsonl")]; E = lab.enc; self.q = ASK[0].format(WHAT[c][3]); h = E(HEAD)
        C = BY_NAME[c]; top = len(C.values) - 1; self.D = [d for d in self.D if d["kind"] != "real" or abs(d["rating"] - 9 * C.values.index(d["value"]) / top) <= 3.5]      # "devastated, celebrating her joy": the writer missed the word
        if c in OTHER: self.D += [dict(split="hand", kind=k, setting="hand", text="".join(t) + ".", rating=None, value=t[1].strip(), name=None, city=None) for k, L in (("other", OTHER[c]), ("real", SAME[c])) for t in L]
        self.D += [dict(split=s, kind="wiki", setting="wiki" + str(i % 10), text=None, ids=t, rating=None) for s, w in (("fit", wiki[:150]), ("test", wiki[150:])) for i, t in enumerate(w)]
        A = [json.loads(l) for l in open(f"{HERE}/texts/across.jsonl")] if os.path.exists(f"{HERE}/texts/across.jsonl") else []; self.D += [dict(d, kind="foreign" if d["rating"] is None else "says", made=d["kind"]) for d in A if d["concept"] == c]; self.of = np.array([d.get("of") or "" for d in self.D])
        self.ids = [d.get("ids") or E(d["text"]) for d in self.D]; self.X = [(h + t, len(h), len(h) + len(t)) for t in self.ids]; self.kind = np.array([d["kind"] for d in self.D]); self.split = np.array([d["split"] for d in self.D]); self.setting = np.array([d["setting"] for d in self.D]); self.rating = torch.tensor([float("nan") if d["rating"] is None else d["rating"] for d in self.D], device=0).double()

    def at(self, split, *kinds): return torch.tensor(np.nonzero((self.split == split) & np.isin(self.kind, kinds))[0], device=0)

    def asked(self, lab, ix, k, name=None):
        out = []
        for i in ix: t, a, b = self.X[i]; out.append((t + lab.enc("\n\n" + (self.q if k == 0 else ASK[k]) + END), a, b))
        return out


def folds(S, ix): s = S.setting[ix.cpu().numpy()]; u = sorted(set(s)); return [torch.tensor(np.isin(s, u[i::5]), device=0) for i in range(5)]


def teach(S, M, kinds, lam, without=None):
    """a readout on the mean states [n, width]: every kind of sentence counts as much as the others of its side"""
    pos, neg = (S.at("fit", *k) for k in kinds); neg = neg[torch.tensor([S.of[i] not in (without if isinstance(without, set) else {without}) for i in neg.tolist()], device=0)] if without else neg; neg = torch.cat([neg, S.at("fit", "wiki")]); ix = torch.cat([pos, neg]); y = torch.cat([torch.ones(len(pos)), -torch.ones(len(neg))]).cuda(); k = S.kind[ix.cpu().numpy()]; w = torch.tensor([1 / ((k == a).sum() * len(set(k[:len(pos)] if i < len(pos) else k[len(pos):]))) for i, a in enumerate(k)], device=0)
    return ix, y, w, (lambda keep: ridge(M[ix[keep]], y[keep], lam, w[keep]))


KINDS = ("real", "synonym", "idea", "other", "neutral", "wiki"); EVERY = KINDS[:3]


def lessons(S, M, L, R, c):
    """M [sentences, layers, width] -> {taught with: (layer index, readout, threshold)}"""
    kinds = KINDS; neg = torch.cat([S.at("test", "neutral"), S.at("test", "other")]); gate = {}
    for n, k in TEACH.items():
        best = max(((lambda s: (s, i, lam))(cv(S, M[:, i], k, lam)) for i in range(len(L)) for lam in LAMS)); _, i, lam = best; ix, y, w, g = teach(S, M[:, i], k, lam); s = g(torch.ones(len(ix), dtype=torch.bool, device=0)); held = out_of_fold(S, M[:, i], k, lam); t = held[y < 0].quantile(.98); z = s(M[:, i]); gate[n] = (i, s, t)
        R.setdefault("detect", {})[n] = dict(layer=L[i], lam=lam, cv=best[0], auc={q: auc(z[S.at("test", q)], z[neg]) for q in kinds[:3]}, open={q: float((z[S.at("test", q)] > t).double().mean()) for q in kinds}, hand={q: float((z[S.at("hand", q)] > t).double().mean()) for q in ("real", "other")} if len(S.at("hand", "real")) else None)
    V = set(BY_NAME[c].values); import re; has = torch.tensor([any(x in V for x in re.findall("[a-z]+", (d["text"] or "").lower())) for d in S.D], device=0); R["detect"]["list"] = dict(open={q: float(has[S.at("test", q)].double().mean()) for q in kinds})
    return gate


def report(S, M, L, R, c, gate):
    kinds = KINDS
    print(f"\n{c}\n  {'taught with':12s} layer | auc: words, synonyms, ideas | open on words synonyms ideas | other senses, neutral, wikipedia | by hand: real, other")
    for n, r in R["detect"].items(): print(f"  {n:12s} {r.get('layer', '')!s:5s} | " + ("  ".join(f"{r['auc'][q]:.2f}" for q in kinds[:3]) if "auc" in r else " " * 16) + " | " + "  ".join(f"{r['open'][q]:.2f}" for q in kinds[:3]) + " | " + "  ".join(f"{r['open'][q]:.2f}" for q in kinds[3:]) + (" | " + "  ".join(f"{r['hand'][q]:.2f}" for q in ("real", "other")) if r.get("hand") else ""), flush=True)
    if len(S.at("test", "foreign")):
        R["foreign"] = {}; both = lambda s_, i, t, sel: float((s_(M[sel, i]) > t).double().mean()); X = {k: S.at("test", k) for k in ("foreign", "says")}
        for n in TEACH: i, s_, t = gate[n]; R["foreign"][n] = dict(foreign=both(s_, i, t, X["foreign"]), says=both(s_, i, t, X["says"]), auc=auc(s_(M[X["says"], i]), s_(M[X["foreign"], i])), auc_all=auc(s_(M[pos_ := torch.cat([S.at("test", k) for k in kinds[:3]]), i]), s_(M[X["foreign"], i])))
        i, lam = L.index(R["detect"]["all"]["layer"]), R["detect"]["all"]["lam"]; un = {}
        for o in sorted(set(S.of) - {""}):
            ix, y, w, g = teach(S, M[:, i], TEACH["all"], lam, without=o); keep = torch.ones(len(ix), dtype=torch.bool, device=0); s_ = g(keep); held = out_of_fold(S, M[:, i], TEACH["all"], lam, without=o); t = held[y < 0].quantile(.98); sel = torch.tensor([v for v in X["foreign"].tolist() if S.of[v] == o], device=0); un[o] = dict(strict=never_met(S, M, L, o), unmet=both(s_, i, t, sel), met=both(*(lambda g_: (g_[1], g_[0], g_[2]))(gate["all"]), sel), n=len(sel), still_opens=both(s_, i, t, pos_))
        R["foreign"]["unmet"] = un; print("  sentences made for other concepts: " + " | ".join(f"{n}: silent ones {r['foreign']:.2f}, telling ones {r['says']:.2f}, auc against the concept's own {r['auc_all']:.2f}" for n, r in R["foreign"].items() if n != "unmet")); print("  a concept it never met: " + ", ".join(f"{o} {r['unmet']:.2f} (met {r['met']:.2f}, n {r['n']}; its own sentences still {r['still_opens']:.2f})" for o, r in un.items()), flush=True)


def degree(S, M, L, R):
    """-> {taught on: {layer index: readout of the rating}}"""
    every = EVERY; axis = {}
    for n, k in (("words", ("real",)), ("ideas", ("idea",)), ("all", every)):
        ix = S.at("fit", *k); y = S.rating[ix]; F = folds(S, ix); best = (-9,)
        for i in range(len(L)):
            for lam in LAMS:
                p = torch.zeros(len(ix), device=0).double()
                for v in F:
                    if v.any(): p[v] = ridge(M[ix[~v], i], y[~v], lam)(M[ix[v], i])
                best = max(best, (rank(p, y), i, lam))
        _, i, lam = best; s = ridge(M[ix, i], y, lam); R.setdefault("read", {})[n] = dict(layer=L[i], lam=lam, cv=best[0], rho={q: rank(s(M[S.at("test", q), i]), S.rating[S.at("test", q)]) for q in every}); axis[n] = {i: ridge(M[ix, i], y, lam) for i in range(len(L))}
    return axis


def main(model, concepts, detect=False):
    lab = Lab(model); lab.enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in DEPTH}); G = General(lab, sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)})); f = f"{HERE}/results/idea_{model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}
    from .quality import wiki; W = [t[:32] for t in wiki(lab.tok, 300, 200)]; h = lab.enc(HEAD)
    # the prompts of the cost: the question of MMLU, the piece of Wikipedia, as one message each
    Q = [(q, len(h), len(q) - len(lab.enc(END))) for q, _ in G.q]; right = G.right.cuda(); base_q = run(lab, Q)[:, G.abcd].argmax(1); T = [(t, 1, len(t)) for t in G.text]
    from .names import Names; NM = Names(lab, L, {v2 for c in WHAT for v in BY_NAME[c].values for v2 in (v, v.lower())}) if not detect else None
    for c in concepts:
        S = Sentences(lab, c, W); M, tok = run(lab, S.X, grab=L, tokens=True); R = (O.setdefault(c, {}) if detect else O.__setitem__(c, {}) or O[c]); R.update(n={f"{s} {k}": int(len(S.at(s, k))) for s in ("fit", "test", "hand") for k in ("real", "other", "synonym", "idea", "neutral", "wiki")})
        kinds, every = KINDS, EVERY
        # 1. detect
        gate = lessons(S, M, L, R, c)
        B = Bench(lab, c, n_val=1, n_test=1); P = lab.prompts(c, "fit", 5); word = {}
        for l in B.layers:
            z = []
            for ix, _, g in forward(lab, [p[0] for p in P], grab=[l]):
                at = 0
                for i in ix: n = len(P[i][0]) - 1; k = torch.ones(n, dtype=torch.bool); k[P[i][1] - 1] = False; z.append(g[l][at:at + n][k.cuda()].cpu()); at += n
            word[l] = detector(B.H[:, :, l], G.other[l], torch.cat(z))[0]
        mid = [l for l in B.layers if l in L][-2]; i = L.index(mid); op = torch.tensor([bool(word[mid](t[i].cuda().float()).any()) for t in tok], device=0); R["detect"]["templates"] = dict(layer=mid, open={q: float(op[S.at("test", q)].double().mean()) for q in kinds}, hand={q: float(op[S.at("hand", q)].double().mean()) for q in ("real", "other")} if len(S.at("hand", "real")) else None)
        report(S, M, L, R, c, gate)
        if detect: json.dump(O, open(f, "w"), indent=1); continue
        # 2. read
        axis = degree(S, M, L, R)
        nm = {}; tw = torch.stack([NM.lab.embeddings()[lab.enc(" " + v)].double().mean(0) for v in BY_NAME[c].values]); un_ = torch.cat([S.at("fit", "neutral", "other", "foreign", "wiki"), S.at("fit", *every)]); third = max(2, len(tw) // 3)
        for i, l in enumerate(L):
            p = NM.f[l](tw); cs = torch.linspace(-1, 1, len(p), device=0).double(); d = (cs[:, None] * (p - p.mean(0))).sum(0) / (cs ** 2).sum(); X_ = M[un_, i].double(); X_ = X_ - X_.mean(0); C_ = X_.T @ X_ / len(X_); C_ = C_ + .1 * C_.trace() / len(C_) * torch.eye(len(C_), device=0, dtype=C_.dtype); nm[i] = (torch.linalg.solve(C_, d), (p[-third:].mean(0) - p[:third].mean(0)).float())
        R["read"]["names"] = dict(by_layer={L[i]: {q: rank(M[S.at("test", q), i].double() @ w_, S.rating[S.at("test", q)]) for q in every} for i, (w_, _) in nm.items()}); R["read"]["names"].update(layer=L[2], rho=R["read"]["names"]["by_layer"][L[2]])      # the middle layer, fixed beforehand
        print("  reading the degree, rank correlation on words, synonyms, ideas: " + " | ".join(f"taught on {n}: " + " ".join(f"{r['rho'][q]:.2f}" for q in every) for n, r in R["read"].items()), flush=True)
        # 3. edit
        dig = torch.tensor([lab.enc(str(i))[0] for i in range(10)], device=0); say = lambda lo: lo[:, dig].softmax(-1) @ torch.arange(10., device=0); ans = lambda ix, l=None, e=None: [run(lab, S.asked(lab, ix, k), l, e) for k in range(3)]
        pos = lambda s: S.at(s, *every); low = lambda s: pos(s)[S.rating[pos(s)] <= 2.5]; high = lambda s: pos(s)[S.rating[pos(s)] >= 6.5]; fitp = pos("fit"); valset = torch.tensor([S.setting[i] in SETTING["fit"][8:] for i in low("fit").tolist()], device=0); va = low("fit")[valset][:90].tolist(); te = low("test")[:240].tolist(); ne = torch.cat([S.at("test", "other")[:80], S.at("test", "neutral")[:60], S.at("test", "foreign")[::2][:120]]).tolist()
        b = {k: ans(x) for k, x in (("val", va), ("test", te), ("none", ne))}; goal = {"val": say(run(lab, S.asked(lab, high("fit")[:120].tolist(), 0))).mean(), "test": say(run(lab, S.asked(lab, high("test")[:240].tolist(), 0))).mean()}; allpos = pos("test").tolist(); R["own rating"] = rank(say(run(lab, S.asked(lab, allpos, 0))), S.rating[allpos]); print(f"  the model's own rating against Nano's: {R['own rating']:.2f}; low sentences {say(b['test'][0]).mean():.1f}, high ones {goal['test']:.1f}")

        def judge(part, ids, l, e):
            n = ans(ids, l, e); o = b[part]; was, now = say(o[0]), say(n[0]); kept = torch.stack([n[k].argmax(1) == o[k].argmax(1) for k in (1, 2)]).all(0); far = goal[part] - was; g = (now - was); return dict(moved=float(g.sum() / far.sum()), kept=float(kept.double().mean()), clean=float(torch.where(kept, g, g.clamp(max=0)).sum() / far.sum()), rating=[float(was.mean()), float(now.mean())], by={q: float((g[m].sum() / far[m].sum())) for q in every if (m := torch.tensor([S.kind[i] == q for i in ids], device=0)).any()})
        lo_, hi_ = low("fit"), high("fit"); E = {}
        big = lab.m.config.hidden_size > 2000               # fewer settings for a large model
        for i, l in enumerate(L):
            if big and i not in (1, 2, 3): continue
            d = (M[hi_, i] - M[lo_, i]).mean(0) if len(hi_) == len(lo_) else M[hi_, i].mean(0) - M[lo_, i].mean(0); E["vector", l] = [(k, (lambda h, w, d=d, k=k: h + k * d)) for k in ((1, 2, 4) if big else (.5, 1, 1.5, 2, 3, 4))]
            C = torch.cat([tok[j][i][::4] for j in fitp.tolist()]).cuda().double(); C = C - C.mean(0); cov = C.T @ C / len(C); cov = cov + .01 * cov.trace() / len(cov) * torch.eye(len(cov), device=0, dtype=cov.dtype); s = axis["all"][i]; w_ = cov @ s.W; w_ = w_ / (s.W @ w_); r = s(M[:, i])[hi_].mean(); E["read+write", l] = [((k, p), (lambda h, w, i=i, s=s, w_=w_, r=r, k=k, p=p: h + ((k * 5. + p * (r - s(h)))[:, None] * w_).to(h))) for k in ((0, 1, 3) if big else (0, 1, 2, 3)) for p in ((1,) if big else (0, 1)) if k + p]
            E["names", l] = [(k, (lambda h, w, d=nm[i][1], k=k: h + k * d)) for k in ((1, 2, 4) if big else (.5, 1, 1.5, 2, 3, 4))]
            if l in B.layers: a_, b_ = B.H[:, B.src, l].flatten(0, 1), B.H[:, [B.nxt(v) for v in B.src], l].flatten(0, 1); g_ = fit(a_, b_, "affine", 11); E["template", l] = [(k, (lambda h, w, g_=g_, k=k: h + k * (g_(h) - h))) for k in (1, 2, 3, 4)]
        here = {}
        for i, l in enumerate(L): lam = max(LAMS, key=lambda v: cv(S, M[:, i], TEACH["all"], v)); ix, y, w, g = teach(S, M[:, i], TEACH["all"], lam); held = out_of_fold(S, M[:, i], TEACH["all"], lam); here[l] = (i, g(torch.ones(len(ix), dtype=torch.bool, device=0)), held[y < 0].quantile(.98))
        @torch.inference_mode()
        def plain(x): return lab.m(x, use_cache=False).logits.float().log_softmax(-1)
        gi, gs, gt = gate["all"]; openf = lambda X: gs(run(lab, X, grab=L)[0][:, gi]) > gt

        def behind(g, l, e, X):
            """the edit behind a gate, for these prompts"""
            if g == "": return e
            if g == "word":
                def z(h, w, q=word[l]):
                    o = q(h); r = h.clone()
                    if o.any(): r[o] = e(h[o], w[o])
                    return r
                return z
            if g == "so far":
                _, s_, t_ = here[l]

                def z(h, w):                                # the tokens of a sentence stand one behind the other
                    c_ = h.double().cumsum(0); first = torch.cat([torch.ones(1, dtype=torch.bool, device=0), w[1:] != w[:-1]]).nonzero()[:, 0]; n_ = torch.diff(torch.cat([first, torch.tensor([len(w)], device=0)])); off = (c_[first] - h[first].double()).repeat_interleave(n_, 0); k_ = torch.arange(len(w), device=0) - first.repeat_interleave(n_) + 1; m = s_((c_ - off) / k_[:, None]) > t_; r = h.clone()
                    if m.any(): r[m] = e(h[m], w[m])
                    return r
                return z
            o = openf(X)

            def z(h, w): m = o[w]; r = h.clone(); r[m] = e(h[m], w[m]); return r
            return z
        for kind in ("names", "vector", "read+write") if big else ("template", "names", "vector", "read+write"):
            for g in ("", "word", "idea", "so far"):
                if big and g == "word" and kind != "vector": continue
                tried = [(judge("val", va, l, behind(g, l, e, [S.X[i] for i in va])), l, k, e) for (q, l), K in E.items() if q == kind and (g != "word" or l in word) for k, e in K]; v, l, k, e = max(tried, key=lambda t: t[0]["clean"] if t[0]["clean"] <= 1 else 2 - t[0]["clean"]); r = judge("test", te, l, behind(g, l, e, [S.X[i] for i in te])); N = ans(ne, l, behind(g, l, e, [S.X[i] for i in ne])); dv = (say(N[0]) - say(b["none"][0])).abs(); r["leak"] = float(dv.mean()); r["leak by"] = {q: float(dv[m].mean()) for q in ("other", "neutral", "foreign") if (m := torch.tensor([S.kind[i] == q for i in ne], device=0)).any()}
                a = run(lab, Q, l, behind(g, l, e, Q))[:, G.abcd].argmax(1); r.update(layer=l, knob=k, mmlu=[float((base_q == right).double().mean()), float((a == right).double().mean())], changed=float((a != base_q).double().mean())); z = behind(g, l, e, T); kl = n = 0
                for at in range(0, len(T), 4):
                    x = torch.tensor([t[0] for t in T[at:at + 4]], device=0); p = plain(x); who = torch.arange(at, at + len(x), device=0)[:, None].expand(-1, LEN - 1).reshape(-1)

                    def hook(_, __, o): h = o[0] if isinstance(o, tuple) else o; h[:, 1:] = z(h[:, 1:].reshape(-1, h.shape[-1]).float(), who).view(len(x), LEN - 1, -1).to(h.dtype); return o
                    hk = lab.L[l].register_forward_hook(hook)
                    q = plain(x)
                    hk.remove(); kl += float((p.exp() * (p - q)).sum(-1)[:, 1:].sum()); n += len(x) * (LEN - 1)
                r["text_kl"] = kl / n; R.setdefault("edit", {})[f"{kind} {g}".strip()] = r
                print(f"  {kind:11s} {g or 'always on':9s} L{l:<2d} {str(k):7s} moved {r['moved']:5.2f} (" + ", ".join(f"{q} {v:.2f}" for q, v in r["by"].items()) + f") kept {r['kept']:.2f} clean {r['clean']:5.2f} | leak {r['leak']:.2f} ({', '.join(f'{q} {v:.2f}' for q, v in r['leak by'].items())}) | MMLU {100 * r['mmlu'][0]:.1f} -> {100 * r['mmlu'][1]:.1f}, changed {100 * r['changed']:.1f} % | text KL {r['text_kl']:.4f}", flush=True)
        json.dump(O, open(f, "w"), indent=1)


def out_of_fold(S, M, kinds, lam, without=None):
    ix, y, w, g = teach(S, M, kinds, lam, without); p = torch.zeros(len(ix), device=0).double()
    for v in folds(S, ix):
        if v.any(): p[v] = g(~v)(M[ix[v]])
    return p


def cv(S, M, kinds, lam, without=None): p = out_of_fold(S, M, kinds, lam, without); y = teach(S, M, kinds, lam, without)[1]; return auc(p[y > 0], p[y < 0])


def never_met(S, M, L, o):
    """opens on silent sentences about concept `o`, when o had no part in anything: not in the layer, the penalty, the examples or the threshold (`unmet` in the files before 2027-01-01 10:28 UTC kept layer and penalty chosen with it)"""
    k = TEACH["all"]; _, i, lam = max((cv(S, M[:, i], k, lam, o), i, lam) for i in range(len(L)) for lam in LAMS); ix, y, w, g = teach(S, M[:, i], k, lam, without=o); s = g(torch.ones(len(ix), dtype=torch.bool, device=0)); t = out_of_fold(S, M[:, i], k, lam, o)[y < 0].quantile(.98); far = S.at("test", "foreign").tolist(); sel = torch.tensor([v for v in far if S.of[v] == o], device=0)
    return dict(layer=L[i], lam=lam, opens=float((s(M[sel, i]) > t).double().mean()), own_sentences=float((s(M[S.at("test", *EVERY), i]) > t).double().mean()), n=len(sel))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(WHAT)); p.add_argument("--detect", action="store_true", help="only the detectors"); a = p.parse_args(); main(a.model, a.concepts.split(","), a.detect)
