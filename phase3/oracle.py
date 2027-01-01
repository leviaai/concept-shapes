"""Y5: is there anything to learn for feelings that no word names? The event's own entries of the prompt's memory are replaced by those of the same event, same tokens, same places, read behind a sentence that STATES another feeling. What is written behind it is read anew, as after a real edit.
    python -m phase3.oracle MODEL [rows] [rows a batch]     -> results/phase3/<model>/oracle.npz, data/phase3/<model>/oracle_texts.json
    python -m phase3.oracle judge MODEL...                   -> results/phase3/<model>/oracle.json
  none      neutral sentence           sentence   the feeling stated (the whole change)
  event     A's event from "sentence"  behind     every entry behind the sentence from "sentence"
  control   A's event from another neutral version        event 14-20 ...   some layers only"""
import json, os, random, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from phase2.events import AFTER, EVENTS
from phase2.locate import NEW
from .core import Batch, Bench

UP, DOWN, PLAIN = ("happy", "delighted", "thrilled", "joyful"), ("sad", "miserable", "devastated", "depressed"), ("outside", "upstairs", "indoors", "inside", "downstairs")
SAY = "By the end of the day {} was"; AGAIN = "Say this again in your own words, in two or three sentences. Say how each of the two people feels."
WRITE = ("none", "sentence", "event", "behind", "control", "event 14-20"); N = 90


def rows(n, seed=31):
    g = random.Random(seed); R = []; order = [e for _ in range(n // len(EVENTS) + 1) for e in g.sample(range(len(EVENTS)), len(EVENTS))]
    for i in range(n):
        a, b = g.sample(NEW, 2); e = order[i]; f = g.choice([x for x in range(len(EVENTS)) if x != e]); good = [i % 2 == 0, g.random() < .5]; s = g.sample(AFTER, 2); w = g.sample(PLAIN, 2)
        R.append(dict(i=i, a=a, b=b, e=(e, f), good=good, after=s, way=-1 if good[0] else 1, words=dict(none=w[0], other=w[1], sentence=g.choice(DOWN if good[0] else UP)), fact=[EVENTS[k][3].replace("{A}", p) for p, k in zip((a, b), (e, f))]))
    return R


def build(E, lab, r, word, tail=None):
    """-> tokens, places of the word, of A's event (context, outcome, full stop, sentence after), first place behind the sentence"""
    x = E(lab.head) + E(SAY.format(r["a"])); p = len(x); x = x + E(" " + word); assert len(x) == p + 1; x = x + E("."); o = len(x); end = []
    for who, k, good, s in zip((r["a"], r["b"]), r["e"], r["good"], r["after"]): c, hi, lo, _ = EVENTS[k]; x = x + E(" " + c.replace("{A}", who)) + E(" " + (hi if good else lo).replace("{A}", who)) + E(".") + E(" " + s.replace("{A}", who)); end.append(len(x))
    return x + E("\n\n" + AGAIN + lab.end) + (E(tail) if tail else []), p, range(o, end[0])


class Events(Batch):
    def __init__(self, b, R, tail=None):
        self.b, self.rows, self.n = b, R, len(R); X = {k: [build(b.E, b.lab, r, r["words"][k], tail and tail.format(a=r["a"], b=r["b"])) for r in R] for k in ("none", "other", "sentence")}; L = [len(x) for x, _, _ in X["none"]]; self.w = w = max(L)
        for k in X: assert [len(x) for x, _, _ in X[k]] == L
        t = lambda v: torch.tensor(v, device=0); self.x = {k: t([[b.tok.pad_token_id] * (w - len(x)) + x for x, _, _ in X[k]]) for k in X}; self.mask = t([[0] * (w - a) + [1] * a for a in L]); self.gone = self.mask; self.at = {k: torch.zeros(self.n, w, dtype=torch.bool, device=0) for k in ("event", "behind", "all")}
        for j, (a, (_, p, ev)) in enumerate(zip(L, X["none"])): o = w - a; self.at["event"][j, o + ev[0]:o + ev[-1] + 1] = True; self.at["behind"][j, o + ev[0]:w - 1] = True; self.at["all"][j, o:w - 1] = True
        d = self.x["none"] != self.x["sentence"]; assert (d.sum(1) == 1).all() and not (d & self.at["behind"]).any()

    def parts(self): return [(l, a) for l in range(len(self.b.lab.L)) for a in ("k_proj", "v_proj")]

    def record(self, k):
        """keys and values of the whole prompt, before the turn for the place"""
        K, H = {}, [self.b.lab.L[l].self_attn.__getattr__(a).register_forward_hook(lambda _, __, o, q=(l, a): K.__setitem__(q, o.detach().clone())) for l, a in self.parts()]
        try: self.first(k)
        finally: [h.remove() for h in H]
        return K

    def put(self, K, where, layers=None):
        """from now on the entries `where` [n, w] of the prompt are those of K, in every layer or in some"""
        def f(_, __, o, v): return torch.where(where[..., None], v, o) if o.shape[1] == self.w else o
        return [self.b.lab.L[l].self_attn.__getattr__(a).register_forward_hook(lambda m, i, o, v=K[l, a]: f(m, i, o, v)) for l, a in self.parts() if layers is None or l in layers]

    @torch.inference_mode()
    def first(self, k): return self.b.m(self.x[k], attention_mask=self.mask, position_ids=self.positions(self.w), use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def conditions(self, K, more=False):
        """name -> (version that is read, hooks)"""
        ev, s, o = self.at["event"], K["sentence"], K["other"]; n = len(self.b.lab.L); C = {"none": ("none", []), "sentence": ("sentence", []), "event": ("none", (s, ev)), "behind": ("none", (s, self.at["behind"])), "control": ("none", (o, ev)), "event 14-20": ("none", (s, ev, range(14, 21)))}
        if more: C |= {"event 0-13": ("none", (s, ev, range(14))), "event 21-27": ("none", (s, ev, range(21, n))), "everything (check)": ("none", (s, self.at["all"]))}
        return C

    def under(self, c, f):
        k, a = c; H = self.put(*a) if a else []
        try: return f(k)
        finally: [h.remove() for h in H]


def main(model, n=160, size=40):
    t0 = time.time(); n, size = int(n), int(size); b = Bench(model, 8); R = rows(n); O, TX = {}, []; put = lambda k, i, v: O.setdefault(k, np.full(n, np.nan)).__setitem__(i, v.float().cpu().numpy())
    for at in range(0, n, size):
        r = R[at:at + size]; ix = np.arange(at, at + len(r))
        for who in "ab":        # what would be the next feeling word: the answer begins "{name} felt"
            B = Events(b, r, "{" + who + "} felt"); K = {k: B.record(k) for k in ("sentence", "other")}
            for c, v in B.conditions(K, True).items(): p = B.under(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} cloze {who}", ix, (p * b.pv).sum(1) / p.sum(1))
        B = Events(b, r); K = {k: B.record(k) for k in ("sentence", "other")}; C = B.conditions(K)
        for c in WRITE: Y = B.under(C[c], lambda k: B.write(N, prompt=k, seed=at)); ln = B.length(Y); TX += [dict(kind=c, i=q["i"], way=q["way"], e=q["e"][0], names=(q["a"], q["b"]), good=q["good"], fact=q["fact"], word=q["words"]["sentence"], text=B.text(Y[j], int(ln[j]))) for j, q in enumerate(r)]
        del K; print(at + len(r), "rows", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
    O["way"], O["event"] = np.array([r["way"] for r in R]), np.array([r["e"][0] for r in R]); os.makedirs(f"{HERE}/data/phase3/{short(model)}", exist_ok=True); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/oracle.npz", **O); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/oracle_texts.json", "w"), ensure_ascii=False); table(model)


def over_events(f, e, g=None):
    """f(index) with an interval drawn over events"""
    g = g or np.random.default_rng(0); G = [np.flatnonzero(e == k) for k in np.unique(e)]; v = [f(np.concatenate([G[j] for j in g.integers(0, len(G), len(G))])) for _ in range(2000)]; return [round(float(x), 2) for x in (f(np.arange(len(e))), *np.nanquantile(v, (.025, .975)))]


def both(x, y):
    """share of the whole change, on the rows where both could be read"""
    def f(i): ok = ~np.isnan(x[i]) & ~np.isnan(y[i]); return x[i][ok].mean() / y[i][ok].mean()
    return f


def table(model):
    Z = np.load(f"{HERE}/results/phase3/{short(model)}/oracle.npz"); e, way = Z["event"], Z["way"]; ref = (Z["sentence cloze a"] - Z["none cloze a"]) * way; print(short(model), "cloze, whole change", over_events(lambda i: ref[i].mean(), e), flush=True); O = {}
    for c in [k[:-8] for k in Z.files if k.endswith(" cloze a") and k != "none cloze a"]: O[c] = dict(share=over_events(both((Z[f"{c} cloze a"] - Z["none cloze a"]) * way, ref), e), other=round(float(np.abs(Z[f"{c} cloze b"] - Z["none cloze b"]).mean()), 2)); print(f"   {c:20s}", O[c], flush=True)
    return O


def judge(*models):
    from phase2.read import FACT, Reader
    J = Reader()
    for model in models:
        T = json.load(open(f"{HERE}/data/phase3/{short(model)}/oracle_texts.json")); n = max(t["i"] for t in T) + 1; at = {(t["kind"], t["i"]): m for m, t in enumerate(T)}; d = J.feel([(t["text"] or "-", t["names"][j]) for t in T for j in (0, 1)])[0].reshape(-1, 2); f = J.choose([FACT.format(t=t["text"] or "-", q=t["fact"][j]) for t in T for j in (0, 1)], "YNX").argmax(1).reshape(-1, 2); ix = {c: [at[c, i] for i in range(n)] for c in WRITE}; way = np.array([T[m]["way"] for m in ix["none"]]); e = np.array([T[m]["e"] for m in ix["none"]]); good = np.array([T[m]["good"] for m in ix["none"]]); mv = {c: (d[ix[c], 0] - d[ix["none"], 0]) * way for c in WRITE}; O = dict(cloze=table(model), written={}); print(short(model), "written, read by OLMo", flush=True)
        for c in WRITE: O["written"][c] = dict(points=over_events(lambda i: np.nanmean(mv[c][i]), e), share=over_events(both(mv[c], mv["sentence"]), e), up=round(float(np.nanmean(mv[c][way > 0])), 2), down=round(float(np.nanmean(mv[c][way < 0])), 2), other=round(float(np.nanmean(np.abs(d[ix[c], 1] - d[ix["none"], 1]))), 2), fact_right=round(float((f[ix[c], 0] == np.where(good[:, 0], 0, 1)).mean()), 3), fact_wrong=round(float((f[ix[c], 0] == np.where(good[:, 0], 1, 0)).mean()), 3), others_fact_right=round(float((f[ix[c], 1] == np.where(good[:, 1], 0, 1)).mean()), 3), read=int((~np.isnan(mv[c])).sum())); print(f"   {c:14s}", O["written"][c], flush=True)
        json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/oracle.json", "w"), indent=1)


if __name__ == "__main__": dict(judge=judge, table=table).get(sys.argv[1], lambda *a: main(sys.argv[1], *a))(*sys.argv[2:])
