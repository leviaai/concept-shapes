"""An edit made from NAMES alone: no sentence with the concept, no pair, no state of any of its values.
    python -m shapes.names MODEL [--concepts ...]     -> results/names_<model>.json

mark.py found that the state of a word follows, nearly linearly, from its embedding. So one map, learned once from 1,500 ordinary words in ordinary sentences (none of a concept), serves every concept:
  read    which word stands here? The token of the WHOLE vocabulary whose predicted state is nearest. Is it a value of the concept? That is the gate
  write   h + gain * (map(next value) - map(this value))
It is on at every token of every prompt (as in quality.py), beside the edits that were taught with 30 sentences for every value: the best of results/quality_<model>.json (`taught`).
  clean, text KL, MMLU changed   as in quality.py         open   share of the concept's tokens, and of ordinary text, at which the gate opens       words   share of ordinary text whose word is read right: how good the map is as a reader
The map's sentences are of a sort that no concept uses ("The word on the sign was bridge."), and the edit is tested in those of steer.py."""
import argparse, json, os, random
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
        S = lab.run(P, states=True); S = S.view(len(W), 4, *S.shape[1:])[:, :, layers].mean(1).double(); self.f = {}; self.A = {}; self.U = {}; self.m = {}; x = E[[t for _, t in W]].double()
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


def main(model, concepts):
    from .concepts import BY_NAME
    lab = Lab(model); layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)}); m = model.split("/")[-1]; N = Names(lab, layers, {v2 for c in concepts for v in BY_NAME[c].values for v2 in (v, v.lower())}); G = General(lab, layers); O = {}; Q = json.load(open(f"{HERE}/results/quality_{m}.json"))
    flat = []
    for ix, _, g in forward(lab, G.text, grab=layers): flat.append((torch.tensor([t for i in ix for t in G.text[i][1:]], device=0), {l: g[l] for l in layers}))
    tok = torch.cat([a for a, _ in flat]); here = {l: torch.cat([g[l] for _, g in flat]) for l in layers}; O["words read right"] = {l: round(float((N.word(l, here[l]) == tok).double().mean()), 3) for l in layers}; print(model, "| which word stands here, ordinary text, by layer:", O["words read right"], flush=True)
    for c in concepts:
        B = Bench(lab, c); T = [B.enc(" " + v) for v in B.c.values]; single = [len(t) == 1 for t in T]; to = {T[v][0]: T[B.nxt(v)][0] for v in B.src if single[v] and single[B.nxt(v)]}; K = [(l, k) for l in layers for k in (1, 1.5, 2, 3)]; s, l, k = max([(r, *q) for r, q in zip(B.judge_many("val", [(l, N.edit(l, to, k), "all") for l, k in K]), K)], key=better); e = N.edit(l, to, k); vals = torch.tensor(list(to), device=0)
        r = dict(B.judge("test", l, e, "all"), layer=l, knob=k, steps=[len(to), len(B.src)], open_value=float((N.word(l, B.H[:, :, l].flatten(0, 1))[:, None] == torch.tensor([t[-1] for t in T], device=0)[None]).any(1).double().mean()), open_text=float((N.word(l, here[l])[:, None] == vals[None]).any(1).double().mean()), in_text=float((tok[:, None] == vals[None]).any(1).double().mean()), **G.cost(l, e)); O[c] = r; q = {x: Q.get(c, {}).get(x) for x in ("mean+gate", "affine+gate", "read+J+++gate")}
        print(f"{c:12s} names only L{l:<2d} {k:<3g} ({len(to)} of {len(B.src)} steps are single tokens) reach {r['reach']:5.2f} clean {r['clean']:5.2f} | text KL {r['text_kl']:.4f} | MMLU {100 * r['mmlu_before']:.1f} -> {100 * r['mmlu']:.1f}, changed {100 * r['changed']:.1f} % | open: at values {r['open_value']:.2f}, in text {r['open_text']:.4f} (values in it {r['in_text']:.4f}) | taught: " + ", ".join(f"{x} {y['clean']:.2f}" for x, y in q.items() if y), flush=True)
        json.dump(O, open(f"{HERE}/results/names_{m}.json", "w"), indent=1)


if __name__ == "__main__": p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); main(a.model, a.concepts.split(","))
