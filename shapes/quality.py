"""An edit that is ALWAYS on, as if it were baked into the model: what does it cost?
    python -m shapes.quality MODEL [--concepts quality,temperature,happiness,month]   -> results/quality_<model>.json

The edit acts on every token of every prompt but the first token (whose state is an outlier in these models). Fitted on all values: this is the case of use, not the test of shape (follow.py).
  clean     as in steer.py: the concept moved, name and city intact, the edit on everywhere, question included
  text KL   how far the next-token predictions on ordinary text (Wikipedia, 32 x 128 tokens) move, in nats a token;  loss: how much worse the text is predicted
  MMLU      right answers of 400 questions, and how many answers are no longer the same
  +gate     the same edit behind a detector (a linear readout: is this token a value of the concept?), trained on the sentences for fitting and other ordinary text; its threshold lets 1 of 1,000 ordinary tokens through
Two monitors that need no benchmark, to see whether they foretell the damage:
  spill     how far the edit moves ordinary text along the J++ directions of 64 ordinary words, in units of their spread there
  size      how far it moves the state at all, relative to its length"""
import argparse, json, os, random
import torch
from .fields import fit
from .follow import along, read_swap, solve
from .lens import LEN, vectors
from .record import HERE
from .steer import Bench, Lab, better


def wiki(tok, n, skip):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    t = "".join(pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))["text"].to_pylist())
    x = tok.encode(t[:LEN * (n + skip) * 12], add_special_tokens=False); return [x[i * LEN:(i + 1) * LEN] for i in range(skip, skip + n)]


def mmlu(tok, n=400):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    R = pq.read_table(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")).to_pylist(); R = random.Random(0).sample([r for r in R if len(r["question"]) < 700], n); out = []
    for r in R: out.append((tok.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + r["question"] + "\n" + "\n".join(f"{a}. {c}" for a, c in zip("ABCD", r["choices"])) + "\nAnswer with the letter only.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False), r["answer"]))
    return out


@torch.inference_mode()
def forward(lab, X, layer=None, edit=None, last=True, grab=None, batch=16):
    """X: lists of tokens. Yields (index, logits [n, vocab] or [n, time, vocab]); grab: also the states behind these layers, all tokens but the first"""
    order = sorted(range(len(X)), key=lambda i: len(X[i])); got = {}
    for at in range(0, len(X), batch):
        ix = order[at:at + batch]; w = max(len(X[i]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); mask = torch.zeros_like(x)
        for j, i in enumerate(ix): x[j, w - len(X[i]):] = torch.tensor(X[i]); mask[j, w - len(X[i]):] = 1
        sel = mask.bool().clone(); sel[torch.arange(len(ix)), torch.tensor([w - len(X[i]) for i in ix])] = False; row, col = (q.cuda() for q in sel.nonzero(as_tuple=True)); hooks = []
        if edit:
            def hook(_, __, o): h = o[0] if isinstance(o, tuple) else o; h[row, col] = edit(h[row, col].float()).to(h.dtype); return o
            hooks.append(lab.L[layer].register_forward_hook(hook))
        for l in grab or (): hooks.append(lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[row, col].float())))
        try: lo = lab.m(x.cuda(), attention_mask=mask.cuda(), use_cache=False, logits_to_keep=1 if last else 0).logits
        finally: [h.remove() for h in hooks]
        yield ix, (lo[:, -1] if last else lo).float(), dict(got)


class General:
    """what the model can do, before and after"""
    def __init__(self, lab, layers):
        self.lab = lab; self.text = wiki(lab.tok, 32, 0); self.q = mmlu(lab.tok); self.abcd = torch.tensor([lab.tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"], device=0); self.base = self.answers(); self.plain = [(ix, a.half().cpu()) for ix, a, _ in forward(lab, self.text, last=False, batch=8)]; self.right = torch.tensor([a for _, a in self.q])
        self.other = {l: torch.cat([g[l].cpu() for _, _, g in forward(lab, wiki(lab.tok, 64, 40), grab=[l])]) for l in layers}      # ordinary tokens, for detectors
        self.here = {l: torch.cat([g[l].cpu() for _, _, g in forward(lab, self.text, grab=[l])]) for l in layers}                      # the text of the test, for the monitors

    def answers(self, layer=None, edit=None):
        out = torch.zeros(len(self.q), dtype=torch.long)
        for ix, lo, _ in forward(self.lab, [q for q, _ in self.q], layer, edit): out[ix] = lo[:, self.abcd].argmax(1).cpu()
        return out

    def cost(self, layer, edit, questions=True):
        kl = loss = n = 0
        for (ix, a), (_, b, _) in zip(self.plain, forward(self.lab, self.text, layer, edit, last=False, batch=8)):   # plain: kept from the start, so that a model with changed weights is not compared with itself
            p, q = a.cuda().float().log_softmax(-1), b.log_softmax(-1); kl += (p.exp() * (p - q)).sum(-1)[:, 1:].sum().item(); y = torch.tensor([self.text[i] for i in ix], device=0)[:, 1:, None]; loss += (p[:, :-1].gather(2, y) - q[:, :-1].gather(2, y)).sum().item(); n += a.shape[0] * (LEN - 1)
        r = dict(text_kl=round(kl / n, 5), loss=round(loss / n, 5))
        if questions: z = self.answers(layer, edit); r.update(mmlu=round((z == self.right).float().mean().item(), 4), mmlu_before=round((self.base == self.right).float().mean().item(), 4), changed=round((z != self.base).float().mean().item(), 4))
        return r


def detector(H, other, inside, rate=1e-3):
    """H [sentences, values, width] against ordinary tokens and the other tokens of the same prompts -> open(h)"""
    a = H.flatten(0, 1).double(); n = other.cuda().double(); m = inside.cuda().double(); X = torch.cat([a, n, m]); y = torch.cat([torch.ones(len(a)), -torch.ones(len(n) + len(m))]).double().cuda()[:, None]; f, _ = solve(X, y, .01); neg = torch.cat([f(n), f(m)])[:, 0]
    t = torch.maximum(neg.quantile(1 - rate), (f(a)[:, 0].mean() + neg.mean()) / 2); return (lambda h: f(h.double())[:, 0] > t), (f(a)[:, 0] > t).double().mean().item()


def gated(edit, open_):
    def g(h, v=None):
        o = open_(h); out = h.clone()
        if o.any(): out[o] = edit(h[o])
        return out
    return g


def go(lab, G, name, words):
    B = Bench(lab, name); c, H, src, nxt = B.c, B.H, B.src, B.nxt; keep = list(range(B.V)); J = vectors(lab, B.words, H, B.layers, ("J++",))["J++"]; O = {l: W / W.norm(dim=1, keepdim=True) for l, W in words.items()}
    P = [p for p in lab.prompts(name, "fit", 5)]; V = {tuple(p[0]): p[1] for p in P}; ins = {}
    for l in B.layers:                                      # tokens of the same prompts that are not the value
        z = []
        for ix, _, g in forward(lab, [p[0] for p in P], grab=[l]):
            at = 0
            for i in ix: n = len(P[i][0]) - 1; k = torch.ones(n, dtype=torch.bool); k[P[i][1] - 1] = False; z.append(g[l][at:at + n][k.cuda()].cpu()); at += n
        ins[l] = torch.cat(z)
    gate = {l: detector(H[:, :, l], G.other[l], ins[l]) for l in B.layers}

    def make(kind, l, k):
        h = H[:, :, l]; a, b = h[:, src].flatten(0, 1), h[:, [nxt(v) for v in src]].flatten(0, 1)
        if kind == "read+J++": return read_swap(c, h, keep, B.step, J[l], k)
        if kind == "along": return along(c, h, keep, B.step, *k)
        f = fit(a, b, kind, 1 if kind == "mean" else k); return (lambda x, v=None: x + k * (f(x) - x)) if kind == "mean" else (lambda x, v=None: f(x))

    def monitor(l, e):
        h = G.here[l].cuda(); d = e(h) - h; s = (h @ O[l].T).std(0); return dict(spill=round(((d @ O[l].T) / s).pow(2).mean().sqrt().item(), 5), size=round((d.norm(dim=1) / h.norm(dim=1)).mean().item(), 5))
    R = {}
    for kind, knobs in {"mean": (.5, 1, 2, 4, 8), "affine": (4, 11), "along": [(2 if not c.cyclic else 3, g) for g in (1, 2, 4)], "read+J++": (2, 4, 8, 16)}.items():
        for g in ("", "+gate"):
            tried = [];
            for l in B.layers:
                for k in knobs: e = make(kind, l, k); e = gated(e, gate[l][0]) if g else e; tried.append((B.judge("val", l, lambda h, v, e=e: e(h), "all"), l, k, e))
            v, l, k, e = max(tried, key=better); r = dict(B.judge("test", l, lambda h, v: e(h), "all"), layer=l, knob=k, **G.cost(l, e), **monitor(l, e)); R[kind + g] = r
            if g: r["open_on_value"] = round(gate[l][1], 3); r["open_on_text"] = round(gate[l][0](G.here[l].cuda()).double().mean().item(), 5)
            for u, l2, k2, e2 in tried[::3]: R.setdefault("points", []).append(dict(kind=kind + g, layer=l2, knob=k2, **G.cost(l2, e2, False), **monitor(l2, e2)))
            print(f"{name:12s} {kind + g:14s} L{l:<2d} {str(k):7s} reach {r['reach']:5.2f} clean {r['clean']:5.2f} | text KL {r['text_kl']:.4f} loss {r['loss']:+.4f} | MMLU {100 * r['mmlu_before']:.1f} -> {100 * r['mmlu']:.1f}, changed {100 * r['changed']:.1f} % | spill {r['spill']:.3f} size {r['size']:.3f}" + (f" | open: value {r['open_on_value']:.2f} text {r['open_on_text']:.4f}" if g else ""), flush=True)
    return R


ORDINARY = " water house city river music school church game company film road army team ship book king story song field tree bridge station village horse stone garden paper letter doctor market kitchen window mountain island forest engine train library island station bank hospital law court judge science language number color sound light night morning street door floor wall table chair phone computer camera picture museum theatre dance sport ball prize".split(" ")[1:]


def ordinary(lab, G, layers, n=64):
    w = [lab.tok.encode(" " + x, add_special_tokens=False) for x in dict.fromkeys(ORDINARY)]; w = [x[0] for x in w if len(x) == 1][:n]
    from .lens import E, clusters, rows
    out = {l: [] for l in layers}
    for at in range(0, len(w), 16):                         # J with their backward rules, clusters of outlying places left out by the median: these words have no sentences to learn weights from
        g, x = rows(lab, w[at:at + 16], True, layers)
        for l in layers: a = clusters(x[l]); out[l].append(torch.stack([g[l].cuda()[:, a == i].mean(1) for i in range(E) if (a == i).any()]).median(0)[0])
    return {l: torch.cat(v) for l, v in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default="quality,temperature,happiness,month"); a = p.parse_args(); lab = Lab(a.model); f = f"{HERE}/results/quality_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}
    layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)}); G = General(lab, layers); cache = f"{HERE}/data/ordinary_{a.model.split('/')[-1]}.pt"
    if os.path.exists(cache): W = {l: w.cuda() for l, w in torch.load(cache).items()}
    else: W = ordinary(lab, G, layers); torch.save({l: w.cpu() for l, w in W.items()}, cache)
    print(a.model, "MMLU", (G.base == G.right).float().mean().item(), flush=True)
    for n in a.concepts.split(","): O[n] = go(lab, G, n, W); json.dump(O, open(f, "w"), indent=1)
