"""Steering written into the weights by hindsight (E10), small model only.
    python -m causal.distil MODEL        -> data/causal/<model>/distil.jsonl, results/causal/distil_<model>.json;   then: judge, table (causal/options.py, stage `distil`)

Every rated answer of the fit and calibration split, steered or not, is an example of SOME degree: the request is rewritten so that it asks for the degree the judge found, and the model learns to give that answer (low-rank change of the weights, 16 dimensions, attention values and queries and the MLP's output). No target was needed to make the examples, and failures of the controller are examples too.
Compared on development sources at 1, 4.5 and 8: the same request before and after, and the frozen open-loop controller and plain answers of this model. What the change costs elsewhere: KL on ordinary text"""
import json, math, os, random, sys, time
import torch
from behave.items import CONCEPTS
from behave.run import Bench, folder, planned, rated, text_sha
from shapes.quality import wiki
from shapes.record import HERE
from .options import GOALS, save, short, told


class Low(torch.nn.Module):
    def __init__(self, lin, r=16, scale=2.): super().__init__(); self.lin, self.scale = lin, scale; w = lin.weight; self.a = torch.nn.Parameter(torch.randn(r, w.shape[1], device=w.device) / math.sqrt(w.shape[1])); self.b = torch.nn.Parameter(torch.zeros(w.shape[0], r, device=w.device))
    def forward(self, x): return self.lin(x) + ((x.float() @ self.a.T) @ self.b.T * self.scale).to(x.dtype)


def examples(b):
    src = {d["id"]: d for d in b.items}; O = {}
    for s in ("pilot", "calibrate", "stretch"):
        T = {text_sha(t): t for l in open(f"{folder(b.model)}/{s}.jsonl") for t in [json.loads(l)["text"]]}
        for r in rated(b.model, s):
            if r["y"] is None or r["y"] < 0 or not r["ended"] or not T[r["text_sha"]] or (r["english"] is not None and (r["english"] < 7 or (r["kept"] or 0) < 6)): continue
            assert r["split"] in ("fit", "calibration"); O[r["id"], r["text_sha"]] = (src[r["id"]], r["y"], T[r["text_sha"]])
    return list(O.values())


def train(b, E, epochs=3, lr=3e-4, size=8):
    """-> the trained parameters, loss on a tenth of the sources before and after"""
    lab = b.lab; lab.m.to(torch.bfloat16); [p.requires_grad_(False) for p in lab.m.parameters()]; P = []
    for l in lab.m.model.layers:
        for o, n in ((l.self_attn, "q_proj"), (l.self_attn, "v_proj"), (l.mlp, "down_proj")): w = Low(getattr(o, n)); setattr(o, n, w); P += [w.a, w.b]
    ids = sorted({e[0]["id"] for e in E}); random.Random(0).shuffle(ids); out = set(ids[:len(ids) // 10]); enc = lambda e: (b.ids(told(b, e[0], e[1])), lab.enc(e[2]) + [lab.tok.eos_token_id]); tr, va = [enc(e) for e in E if e[0]["id"] not in out], [enc(e) for e in E if e[0]["id"] in out]; n = {}; [n.__setitem__((e[0]["concept"], e[1]), n.get((e[0]["concept"], e[1]), 0) + 1) for e in E]

    def loss(B):
        w = max(len(q) + len(a) for q, a in B); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); y = torch.full((len(B), w), -100)
        for i, (q, a) in enumerate(B): k = len(q) + len(a); x[i, :k] = torch.tensor(q + a); m[i, :k] = 1; y[i, len(q):k] = torch.tensor(a)
        lo = lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False).logits; s = (y[:, 1:] >= 0).cuda(); return torch.nn.functional.cross_entropy(lo[:, :-1][s].float(), y[:, 1:].cuda()[s])

    @torch.no_grad()
    def held(): return sum(float(loss(va[i:i + 16])) * len(va[i:i + 16]) for i in range(0, len(va), 16)) / len(va)
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=.01); steps = epochs * (len(tr) // size); rng = random.Random(0); H = [held()]; t = 0; best = None
    for ep in range(epochs):
        rng.shuffle(tr)
        for i in range(0, len(tr) - size + 1, size):
            for g in opt.param_groups: g["lr"] = lr * min(1, (t + 1) / 20) * .5 * (1 + math.cos(math.pi * t / steps))
            opt.zero_grad(); loss(tr[i:i + size]).backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step(); t += 1
        H.append(held()); print("epoch", ep + 1, "loss on sources left out", [round(h, 3) for h in H], flush=True)
        if best is None or H[-1] < best[0]: best = (H[-1], ep + 1, [p.detach().clone() for p in P])
    [p.data.copy_(v) for p, v in zip(P, best[2])]; return dict(examples=len(E), sources_left_out=len(out), loss=H, kept_epoch=best[1], numbers=sum(p.numel() for p in P), degrees={c: [n.get((c, d), 0) for d in range(10)] for c in CONCEPTS})


@torch.inference_mode()
def plain(lab, X): return torch.cat([lab.m(X[i:i + 4], use_cache=False).logits[:, 8:].float().log_softmax(-1).half().cpu() for i in range(0, len(X), 4)])


def main(model):
    b = Bench(model); lab = b.lab; X = torch.tensor([t[:128] for t in wiki(lab.tok, 16, 64)], device=0); R = []
    for c in CONCEPTS: D = b.of(c, "development"); R += [b.row(d, 0, "asked", t, body=told(b, d, t)) for d in D for t in GOALS] + planned(b, c, [b.row(d, s, "none") for d in D for s in (0, 1)] + [b.row(d, 0, m, t) for d in D for t in GOALS for m in ("curve+start, soft gate",)], None)
    b.go(R); p0 = plain(lab, X); t0 = time.time(); info = train(b, examples(b)); info["seconds"] = time.time() - t0; q = plain(lab, X); info["kl_of_ordinary_text"] = float(sum((a.float().exp() * (a.float() - c.float())).sum(-1).mean() for a, c in zip(p0, q)) / len(q)); print(info, flush=True)
    N = [b.row(d, 0, "distilled", t, body=told(b, d, t)) for c in CONCEPTS for d in b.of(c, "development") for t in GOALS] + [b.row(d, 0, "distilled, not asked") for c in CONCEPTS for d in b.of(c, "development")]; b.go(N); save(model, "distil", R + N); json.dump(dict(model=model, **info), open(f"{HERE}/results/causal/distil_{short(model)}.json", "w"), indent=1)


if __name__ == "__main__": os.makedirs(f"{HERE}/results/causal", exist_ok=True); main(sys.argv[1])
