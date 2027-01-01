"""An edit made from NAMES alone: no sentence with the concept, no pair, no state of any of its values.
    python -m shapes.names MODEL|nano [--concepts ...]     -> results/names_<model>.json      (nano: the card free)
    python -m shapes.names MODEL|nano --swaps              -> results/swaps_<model>.json

mark.py found that the state of a word follows, nearly linearly, from its embedding. So one map, learned once from 1,500 ordinary words in ordinary sentences (none of a concept), serves every concept:
  read    which word stands here? The token of the WHOLE vocabulary whose predicted state is nearest. Is it a value of the concept? That is the gate
  write   h + gain * (map(next value) - map(this value))
It is on at every token of every prompt (as in quality.py), beside the edits that were taught with 30 sentences for every value: the best of results/quality_<model>.json (`taught`).
  clean, text KL, MMLU changed   as in quality.py         open   share of the concept's tokens, and of ordinary text, at which the gate opens       words   share of ordinary text whose word is read right: how good the map is as a reader
  input   the same swap made in the prompt itself, token for token: the plain way to do it, and the most that an edit of this kind can reach. An edit in the first blocks is hardly more than that; the question is how deep the names still tell the states
--swaps: 300 ordinary words that the map has never seen, each turned into another one at random, all 300 swaps in one table. `spared`: words outside the table that are still answered the same.
The map's sentences are of a sort that no concept uses ("The word on the sign was bridge."), and the edit is tested in those of steer.py."""
import argparse, json, os, random, re
import torch
from .follow import solve
from .mark import pool
from .quality import General, forward
from .record import HERE
from .steer import TASK, TASK2, Bench, Lab, better

FRAME = ["The word on the sign was{}", "He looked it up and wrote{}", "They talked about the{}", "Someone said it was{}", "She thought of{}", "In the end it was{}", "I remember the{}", "We heard about{}"]; DIM = 256


class Names:
    def __init__(self, lab, layers, avoid, seed=0):
        self.lab = lab; W = pool(lab, avoid); E = lab.embeddings(); enc = lambda s: lab.tok.encode(s, add_special_tokens=False); head = enc(lab.head); P = []; r = random.Random(seed)
        for w, t in W:
            for f in r.sample(FRAME, 4): a = head + enc(f.format("")) + [t]; P.append((a + enc(".")[:1], len(a) - 1, range(len(head), len(a)), 0, 0))
        n = len(P) if hasattr(lab, "many") else 400; S = torch.cat([lab.run(P[i:i + n], states=True)[:, layers] for i in range(0, len(P), n)]); S = S.view(len(W), 4, *S.shape[1:]).mean(1).double(); self.f = {}; self.A = {}; self.U = {}; self.m = {}; x = E[[t for _, t in W]].double()
        for i, l in enumerate(layers):
            f, _ = solve(x, S[:, i], .1); self.f[l] = f; p = f(x); self.m[l] = p.mean(0); U = torch.linalg.svd(p - p.mean(0), full_matrices=False)[2][:DIM].T; self.U[l] = U; A = torch.cat([(f(E[a:a + 8192].double()) - self.m[l]) @ U for a in range(0, len(E), 8192)]); self.A[l] = (A / A.norm(dim=1, keepdim=True)).float()

    def word(self, l, h):
        """the token that stands here, as the state tells it"""
        z = (h.double() - self.m[l]) @ self.U[l]; z = (z / z.norm(dim=1, keepdim=True)).float(); return torch.cat([(q @ self.A[l].T).argmax(1) for q in z.split(2048)])

    def edit(self, l, to, k):
        """to: {token: token}"""
        E = self.lab.embeddings(); a, b = (torch.tensor(x, device=0) for x in (list(to), list(to.values()))); D = self.f[l](E[b].double()) - self.f[l](E[a].double())

        def e(h, v=None):
            w = self.word(l, h); hit = (w[:, None] == a[None]); i = hit.any(1); z = h.clone()
            if i.any(): z[i] = h[i] + (k * D[hit[i].double().argmax(1)]).to(h)
            return z
        return e


def swapped(P, to):
    """the swap in the prompt itself"""
    return [([to.get(t, t) for t in p[0]], *p[1:]) for p in P]


class NanoCost:
    """200 questions of MMLU for Nano, many edits a pass"""
    def __init__(self, lab, n=200):
        from .quality import mmlu
        enc = lab.tok.encode

        class T:
            def encode(self, s, add_special_tokens=False): return enc(s.replace("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", lab.head).replace("<|im_end|>\n<|im_start|>assistant\n", lab.end))
        Q = mmlu(T(), n); self.P = [(q, len(q) - 1, range(len(q)), 0, 0) for q, _ in Q]; self.right = torch.tensor([a for _, a in Q]); self.abcd = [enc(x)[0] for x in "ABCD"]; self.base = lab.run(self.P)[:, self.abcd].argmax(1).cpu()

    def read(self, lo): a = lo[:, self.abcd].argmax(1).cpu(); return dict(mmlu=float((a == self.right).double().mean()), mmlu_before=float((self.base == self.right).double().mean()), changed=float((a != self.base).double().mean()))


def setup(model, concepts, layers=None):
    from .concepts import BY_NAME
    avoid = {v2 for c in concepts for v in BY_NAME[c].values for v2 in (v, v.lower())} if isinstance(concepts, list) else concepts
    if model == "nano": from .nano_edit import NanoLab; layers = [1, 4, 10, 16]; lab = NanoLab(layers)
    else: lab = Lab(model); layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)})
    return lab, layers, Names(lab, layers, avoid)


def main(model, concepts):
    nano = model == "nano"; lab, layers, N = setup(model, concepts); m = "Mistral-5-Nano" if nano else model.split("/")[-1]; O = {}; f = f"{HERE}/results/quality_{m}.json"; Q = json.load(open(f)) if os.path.exists(f) else {}
    if nano: lab.load([p for c in concepts for part, n in (("fit", 30), ("val", 3), ("test", 16)) for p in lab.prompts(c, part, n)]); G = NanoCost(lab)
    else:
        G = General(lab, layers); flat = []
        for ix, _, g in forward(lab, G.text, grab=layers): flat.append((torch.tensor([t for i in ix for t in G.text[i][1:]], device=0), {l: g[l] for l in layers}))
        tok = torch.cat([a for a, _ in flat]); here = {l: torch.cat([g[l] for _, g in flat]) for l in layers}; O["words read right"] = {l: round(float((N.word(l, here[l]) == tok).double().mean()), 3) for l in layers}; print(model, "| which word stands here, ordinary text, by layer:", O["words read right"], flush=True)
    for c in concepts:
        B = Bench(lab, c); T = [B.enc(" " + v) for v in B.c.values]; single = [len(t) == 1 for t in T]; to = {T[v][0]: T[B.nxt(v)][0] for v in B.src if single[v] and single[B.nxt(v)]}; K = [(l, k) for l in layers for k in (1, 1.5, 2, 3)]; V = list(zip(B.judge_many("val", [(l, N.edit(l, to, k), "all") for l, k in K]), K)); by = [max([(r, *q) for r, q in V if q[0] == l], key=better) for l in layers]; _, l, k = max(by, key=better); vals = torch.tensor(list(to), device=0)
        J = [(x, N.edit(x, to, z), "all") for _, x, z in by]; R = B.judge_many("test", J); mine = [x for _, x, _ in by].index(l); inp = B.score("test", lab.run(swapped(B.asked("test"), to)).cuda())
        r = dict(R[mine], layer=l, knob=k, steps=[len(to), len(B.src)], by_layer={x: dict(reach=q["reach"], clean=q["clean"], knob=z) for (_, x, z), q in zip(by, R)}, input={q: inp[q] for q in ("reach", "clean", "kept")}, open_value=float((N.word(l, B.H[:, :, l].flatten(0, 1))[:, None] == torch.tensor([t[-1] for t in T], device=0)[None]).any(1).double().mean()))
        if nano: a, = lab.many([(G.P, l, N.edit(l, to, k), "all")]); r.update(G.read(a)); q = {}
        else: r.update(open_text=float((N.word(l, here[l])[:, None] == vals[None]).any(1).double().mean()), in_text=float((tok[:, None] == vals[None]).any(1).double().mean()), **G.cost(l, N.edit(l, to, k))); q = {x: Q.get(c, {}).get(x) for x in ("mean+gate", "affine+gate", "read+J+++gate")}
        O[c] = r; print(f"{c:12s} names only L{l:<2d} {k:<3g} ({len(to)} of {len(B.src)} steps are single tokens) reach {r['reach']:5.2f} clean {r['clean']:5.2f} | swapped in the prompt itself {inp['clean']:5.2f} | by layer " + " ".join(f"{x}: {z['clean']:.2f}" for x, z in r["by_layer"].items()) + (f" | text KL {r['text_kl']:.4f}" if "text_kl" in r else "") + f" | MMLU {100 * r['mmlu_before']:.1f} -> {100 * r['mmlu']:.1f}, changed {100 * r['changed']:.1f} % | open at values {r['open_value']:.2f}" + (f", in text {r['open_text']:.4f} (values in it {r['in_text']:.4f})" if "open_text" in r else "") + (" | taught: " + ", ".join(f"{x} {y['clean']:.2f}" for x, y in q.items() if y) if q else ""), flush=True)
        json.dump(O, open(f"{HERE}/results/names_{m}.json", "w"), indent=1)


SAY = {"val": "{who} from {city} wrote down the word{w}", "test": "A card in {city}, signed by {who}, carries the word{w}"}; ASKW = ["Which word is it? Answer with that one word.", "What is the person's name? Answer with one word.", "Which city is mentioned? Answer with one word."]
OURS = set(re.findall("[a-z]+", " ".join([*SAY.values(), *ASKW]).lower()))      # the words of the sentences and questions themselves: swapping them would change what is asked


def swaps(model, n=300):
    from .steer_names import CITIES, NAMES
    from .mark import pool
    import types
    if model == "nano": from .nano_edit import Tok; tk = Tok()
    else: from transformers import AutoTokenizer; tk = AutoTokenizer.from_pretrained(model)
    one = lambda s: len(tk.encode(s, add_special_tokens=False)) == 1; r = random.Random(0); W = [w for w, _ in pool(types.SimpleNamespace(tok=tk), OURS) if all(map(one, (w, w.capitalize(), " " + w.capitalize())))]; held = r.sample(W, n); lab, layers, N = setup(model, {x for w in held for x in (w, w.capitalize())}); nano = model == "nano"; enc = lambda s: lab.tok.encode(s, add_special_tokens=False); h = enc(lab.head); forms = torch.tensor([[enc(f)[0] for f in (w, w.capitalize(), " " + w, " " + w.capitalize())] for w in held], device=0); tok = [enc(" " + w)[0] for w in held]
    o = list(range(n)); r.shuffle(o); nxt = [0] * n
    for a, b in zip(o, o[1:] + o[:1]): nxt[a] = b           # one long circle: everybody gets a new word, nobody twice
    other = [w for w, t in pool(lab, set(held)) if all(map(one, (w, w.capitalize())))][:100]

    def prompts(words, part):
        q = random.Random(part); out = []
        for i, w in enumerate(words):
            who, city = q.choice(NAMES), q.choice(CITIES); a, tail = SAY[part].format(who=who, city=city, w="\0").split("\0"); t = h + enc(a) + enc(" " + w)
            for k, ask in enumerate(ASKW): out.append((t + enc(f"{tail}. {ask}{lab.end}"), len(t) - 1, range(len(h), len(t)), i, k))
        return out
    def score(lo, b, ix):
        lo, b = (x.view(len(ix), 3, -1) for x in (lo.cuda(), b.cuda())); word = lambda z: z[:, 0][:, forms].amax(2).argmax(1); was, now = word(b), word(lo); ix = torch.tensor(ix, device=0); known = was == ix; hit = known & (now == torch.tensor(nxt, device=0)[ix]); ok = (lo[:, 1:].argmax(2) == b[:, 1:].argmax(2)).all(1); return dict(reach=float(hit.sum() / known.sum()), clean=float((hit & ok).sum() / known.sum()), kept=float(ok.double().mean()), known=float(known.double().mean()))
    table = {tok[i]: tok[nxt[i]] for i in range(n)}; v = r.sample(range(n), 60); PV = prompts([held[i] for i in v], "val"); PT = prompts(held, "test"); PO = [p for p in prompts(other, "test") if p[4] == 0]; run = (lambda J: lab.many(J)) if nano else (lambda J: [lab.run(*j).cpu() for j in J]); bv, bt, bo = (lab.run(P).cpu() for P in (PV, PT, PO)); K = [(l, k) for l in layers for k in (1, 1.5, 2)]; best = {}
    for (l, k), lo in zip(K, run([(PV, l, N.edit(l, table, k), "all") for l, k in K])):
        s = score(lo, bv, v)
        if l not in best or s["clean"] > best[l][0]["clean"]: best[l] = (s, k)
    al = list(range(n)); O = dict(n=n, by_layer={}); same = lambda lo: float((lo.cuda().argmax(1) == bo.cuda().argmax(1)).double().mean()); O["input"] = dict(score(lab.run(swapped(PT, table)), bt, al), spared=same(lab.run(swapped(PO, table))))
    for (l, (_, k)), a, b in zip(best.items(), run([(PT, l, N.edit(l, table, k), "all") for l, (_, k) in best.items()]), run([(PO, l, N.edit(l, table, k), "all") for l, (_, k) in best.items()])): O["by_layer"][l] = dict(score(a, bt, al), knob=k, spared=same(b), read=float((N.word(l, lab.run(PT[::3], states=True)[:, l]) == torch.tensor(tok, device=0)).double().mean()))
    l = max(best, key=lambda l: best[l][0]["clean"]); e = N.edit(l, table, best[l][1]); O["chosen"] = l
    if nano: G = NanoCost(lab); a, = lab.many([(G.P, l, e, "all")]); O["cost"] = G.read(a); O["cost of input"] = G.read(lab.run(swapped(G.P, table)))
    else:
        G = General(lab, layers); O["cost"] = G.cost(l, e); t, q = G.text, G.q; G.text = [[table.get(x, x) for x in y] for y in t]; G.q = [([table.get(x, x) for x in y], a) for y, a in q]; O["cost of input"] = G.cost(l, lambda h, v=None: h)
    f = lambda s: f"reach {s['reach']:.2f} clean {s['clean']:.2f}, words outside the table the same {s['spared']:.2f}"; print(f"{model}: {n} swaps of unseen words at once (known {O['input']['known']:.2f})\n  in the prompt itself: {f(O['input'])}"); [print(f"  block {l:<2d} gain {s['knob']}: {f(s)}; word read right {s['read']:.2f}") for l, s in O["by_layer"].items()]; print("  cost of the edit:", O["cost"], "\n  of the same swaps in the prompt:", O["cost of input"]); json.dump(O, open(f"{HERE}/results/swaps_{'Mistral-5-Nano' if nano else model.split('/')[-1]}.json", "w"), indent=1)


if __name__ == "__main__": p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); p.add_argument("--swaps", action="store_true"); a = p.parse_args(); swaps(a.model) if a.swaps else main(a.model, a.concepts.split(","))
