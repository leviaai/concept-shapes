"""Edits that depend on the state, in Mistral 5 Nano (95B): sections 3, 5 and 6 of the README, which its engine cannot do, through nano_model.py.
    python -m shapes.nano_edit [--concepts ...]     -> results/steer_Mistral-5-Nano.json      (the card has to be free; 63 GB of RAM)

The same sentences, questions, edits and measures as steer.py and follow.py. Blocks at 10, 25, 40 and 60 % of the depth. All settings go through the model in one pass, as edited copies of the same prompts.
  seen, wide, unseen   as in steer.py: this step among the examples; on every token of the sentence; both values of the step left out of everything that is fitted
  along                follow.py's curve, for unseen steps
  always on            the edit on every token of every prompt, MMLU included, bare and behind a linear detector (is this token a value of the concept?)"""
import argparse, json, os, random, time
import torch
from .fields import fit
from .follow import along
from .nano_model import H as WIDTH, Nano, chat, tokenizer
from .record import HERE
from .steer import TASK, Bench, Lab, better


class Tok:
    def __init__(self): self.t = tokenizer()
    def encode(self, s, add_special_tokens=False): return self.t.encode(s, add_special_tokens=False).ids
    def decode(self, i): return self.t.decode(i, skip_special_tokens=False)


class NanoLab(Lab):
    """steer.py's Lab on the white-box Nano. What is not edited comes from one pass over everything (`load`); edits are collected and run together (`many`)"""
    def __init__(self, blocks=(4, 10, 16, 24)):
        self.tok = Tok(); self.n = Nano(); self.L = range(40); self.blocks = list(blocks); a = chat("\0"); self.head, self.end = a.split("\0"); self.seen = {}

    def embeddings(self): return self.n.emb.cuda().float()

    def load(self, P, extra=(), room=200_000):
        """P: prompts of Lab.prompts; the state at the value's place and the logits of each are kept. extra: bare token lists, all their states kept"""
        new = list({tuple(p[0]): p for p in P}.values()); X = [p[0] for p in new] + [list(x) for x in extra]; pl = [[p[1]] for p in new] + [list(range(1, len(x))) for x in extra]; L, T = [], []; at = 0
        while at < len(X):
            n = at; size = 0
            while n < len(X) and (n == at or size + len(X[n]) < room): size += len(X[n]); n += 1
            t0 = time.time(); (l,), t = self.n.run(X[at:n], grab=self.blocks, places=pl[at:n]); print(f"  {n - at} plain prompts, {size} tokens, {time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True); L.append(l); T.append(t); at = n
        lo, st = torch.cat(L), torch.cat(T)
        for i, p in enumerate(new): self.seen[tuple(p[0])] = (st[i], lo[i])
        at = len(new); out = []
        for i, x in enumerate(extra): n = len(x) - 1; out.append(st[at:at + n]); at += n
        return lo[len(new):], out

    def run(self, P, layer=None, edit=None, wide=False, states=False):
        if edit: return self.many([(P, layer, edit, wide)])[0]
        miss = [p for p in P if tuple(p[0]) not in self.seen]
        if miss: self.load(miss)
        if not states: return torch.stack([self.seen[tuple(p[0])][1] for p in P]).cuda()
        h = torch.zeros(len(P), 40, WIDTH, device=0); h[:, self.blocks] = torch.stack([self.seen[tuple(p[0])][0] for p in P]).cuda(); return h

    def many(self, J, room=200_000):
        """J: [(prompts, block, edit(h, value), wide)] -> logits for each, as many copies a pass as fit on the card"""
        out = []; at = 0
        while at < len(J):
            n = at; X, ix, size = [], {}, 0
            while n < len(J) and (n == at or size + sum(len(p[0]) for p in J[n][0]) < room):
                for p in J[n][0]:
                    if tuple(p[0]) not in ix: ix[tuple(p[0])] = len(X); X.append(p[0]); size += len(p[0])
                size += sum(len(p[0]) for p in J[n][0]); n += 1
            E, back = [], []
            for P, layer, edit, wide in J[at:n]:
                w = [ix[tuple(p[0])] for p in P]; u = list(dict.fromkeys(w)); back.append([u.index(i) for i in w])      # the same prompt can come twice
                lo, hi, val = (torch.full((len(X),), -1, device=0) for _ in range(3))
                for i, p in zip(w, P): lo[i], hi[i] = (1, len(p[0])) if wide == "all" else (p[2][0], p[2][-1] + 1) if wide else (p[1], p[1] + 1); val[i] = p[3]

                def f(h, who, place, edit=edit, lo=lo, hi=hi, val=val): s = (place >= lo[who]) & (place < hi[who]); z = h.clone(); z[s] = edit(h[s], val[who[s]]).to(h); return z
                E.append((layer, u, f))
            t0 = time.time(); r, _ = self.n.run(X, edits=E); out += [x[b] for x, b in zip(r[1:], back)]; print(f"  {n - at} edits, {size} tokens in one pass, {time.time() - t0:.0f} s", flush=True); at = n
        return out


def go(lab, B, name):
    c, H, src, nxt = B.c, B.H, B.src, B.nxt

    def edits(kind, l, k, out=None):
        """out: the step whose values the fit does not see"""
        if kind == "along": return along(c, H[:, :, l], [v for v in range(B.V) if v not in (out, nxt(out))], B.step, *k)
        s = [v for v in src if out is None or not {v, nxt(v)} & {out, nxt(out)}]; a, b = H[:, s, l], H[:, [nxt(v) for v in s], l]
        if kind == "lookup": T = (H[:, [nxt(v) for v in range(B.V)], l] - H[:, :, l]).mean(0); return lambda h, v: h + T[v]
        f = fit(a.flatten(0, 1), b.flatten(0, 1), kind, k or 1); return (lambda h, v: h + k * (f(h) - h)) if kind == "mean" else (lambda h, v: f(h))

    def unseen(kind, l, k):
        E = {o: edits(kind, l, k, o) for o in src}

        def e(h, v):
            z = h.clone()
            for o in v.unique().tolist(): i = v == o; z[i] = E[o](h[i], v[i])
            return z
        return e
    K = dict(mean=(1, 2, 4), affine=(4, 11), shuffled=(8,), lookup=(0,)); J, key = [], []
    for l in lab.blocks:
        for kind, knobs in K.items():
            for k in knobs:
                for w in ("seen", "wide")[:1 if kind == "shuffled" else 2]: J.append((B.asked("val"), l, edits(kind, l, k), w == "wide")); key.append((kind, w, l, k))
                if kind in ("mean", "affine"): J.append((B.asked("val"), l, unseen(kind, l, k), False)); key.append((kind, "unseen", l, k))
        for k in [(3 if c.cyclic else 2, g) for g in (1, 2, 4)]: J.append((B.asked("val"), l, unseen("along", l, k), False)); key.append(("along", "unseen", l, k))
    best = {}
    for (kind, w, l, k), lo in zip(key, lab.many(J)):
        v = (B.score("val", lo.cuda()), l, k)
        if (kind, w) not in best or better(v) > better(best[kind, w]): best[kind, w] = v
    best["nothing", "seen"] = ({}, lab.blocks[0], 0); K["nothing"] = (0,); nothing = lambda h, v: h                     # the floor of `kept`: the same prompts once more
    J = [(B.asked("test"), l, nothing if kind == "nothing" else unseen(kind, l, k) if w == "unseen" else edits(kind, l, k), w == "wide") for (kind, w), (_, l, k) in best.items()]; R = {}
    for ((kind, w), (_, l, k)), lo in zip(best.items(), lab.many(J)): R.setdefault(kind, {})[w] = dict(B.score("test", lo.cuda()), layer=l, knob=k)
    f = lambda r, w: f"{w} L{r[w]['layer']:<2d} {str(r[w]['knob']):6s} reach {r[w]['reach']:5.2f} kept {r[w]['kept']:.2f} clean {r[w]['clean']:5.2f} KL {r[w]['kl']:.2f}" if w in r else " " * 60
    for kind, r in R.items(): print(f"{name:12s} {kind:9s} " + " | ".join(f(r, w) for w in ("seen", "unseen", "wide")), flush=True)
    return R


def main(concepts, cost=True):
    from .quality import detector, gated, mmlu, wiki
    f = f"{HERE}/results/steer_Mistral-5-Nano.json"; O = json.load(open(f)) if os.path.exists(f) else {}; lab = NanoLab(); E = lambda s: lab.tok.encode(s); P = [p for c in concepts for part, n in (("fit", 30), ("val", 3), ("test", 16)) for p in lab.prompts(c, part, n)]
    class T:                                                # quality.py's questions, in Nano's chat format
        def encode(self, s, add_special_tokens=False): return E(s.replace("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", lab.head).replace("<|im_end|>\n<|im_start|>assistant\n", lab.end))
    Q = mmlu(T(), 200) if cost else []; right = torch.tensor([a for _, a in Q]); W = [[1] + w for w in wiki(lab.tok, 64, 40)] if cost else []; inside = [p for c in concepts for p in lab.prompts(c, "fit", 5)]
    t0 = time.time(); lo, st = lab.load(P, [q for q, _ in Q] + W + [p[0] for p in inside]); print(f"all plain prompts: {time.time() - t0:.0f} s", flush=True); abcd = [E(x)[0] for x in "ABCD"]; base = lo[:len(Q), abcd].argmax(1); text = torch.cat(st[len(Q):len(Q) + len(W)]) if cost else None; st_in = st[len(Q) + len(W):]
    if cost: print("MMLU", (base == right).double().mean().item())
    B = {c: Bench(lab, c) for c in concepts}
    for c in concepts: b = B[c]; d = b.D["test"]; print(c, "known:", b.score("test", torch.stack([lab.seen[tuple(p[0])][1] for p in b.asked("test")]).cuda()))
    for c in concepts:
        O.setdefault(c, {}).update(go(lab, B[c], c)); json.dump(O, open(f, "w"), indent=1)
        if not cost: continue
        b = B[c]; J, key = [], []; at = concepts.index(c) * 5 * b.V; n0 = sum(5 * B[x].V for x in concepts[:concepts.index(c)]); mine = range(n0, n0 + 5 * b.V); gate = {}
        for i, l in enumerate(lab.blocks): z = torch.cat([torch.cat([st_in[j][:inside[j][1] - 1, i], st_in[j][inside[j][1]:, i]]) for j in mine]); gate[l] = detector(b.H[:, :, l], text[:, i], z)[0]
        for kind in ("mean", "affine"):
            for g in ("", "+gate"):
                l, k = (O[c][kind]["seen" if g else "wide"][x] for x in ("layer", "knob")); h = b.H; a_, b_ = h[:, b.src, l].flatten(0, 1), h[:, [b.nxt(v) for v in b.src], l].flatten(0, 1); q = fit(a_, b_, kind, k); e = (lambda h, v, q=q, k=k: h + k * (q(h) - h)) if kind == "mean" else (lambda h, v, q=q: q(h)); e = gated(lambda h, e=e: e(h, None), gate[l]) if g else e; J += [(b.asked("test"), l, e, "all"), ([(q_, len(q_) - 1, range(len(q_)), 0, 0) for q_, _ in Q], l, e, "all")]; key.append((kind + g, l, k))
        r = lab.many(J)
        for n, (kind, l, k) in enumerate(key): a = r[2 * n + 1][:, abcd].argmax(1).cpu(); s = dict(b.score("test", r[2 * n].cuda()), layer=l, knob=k, mmlu_before=(base == right).double().mean().item(), mmlu=(a == right).double().mean().item(), changed=(a != base).double().mean().item()); O[c].setdefault("always on", {})[kind] = s; print(f"{c:12s} always on {kind:12s} L{l:<2d} {k} reach {s['reach']:5.2f} clean {s['clean']:5.2f} | MMLU {100 * s['mmlu_before']:.1f} -> {100 * s['mmlu']:.1f}, changed {100 * s['changed']:.1f} %", flush=True)
        json.dump(O, open(f, "w"), indent=1)


if __name__ == "__main__": p = argparse.ArgumentParser(); p.add_argument("--concepts", default=",".join(TASK)); p.add_argument("--no-cost", action="store_true"); a = p.parse_args(); main(a.concepts.split(","), not a.no_cost)
