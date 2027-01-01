"""Y3: is shapes/lens.py the estimator of the J++ code (github.com/safety-research/jpp_lens, read at d7efc0d)?
    python -m phase3.lens_audit same MODEL UPSTREAM/src      their trainer and our gradients on the same text: equal once the division is left out?
    python -m phase3.lens_audit swaps MODEL concept,...      what the differences do to the directions and to the swaps    -> results/phase3/<model>/lens_<concept>.json
Differences found by reading:            theirs                                                    ours
  places summed                          kept places p' >= p, last one left out                    all places p' >= p, last one in
  weight of a place                      1 (sum over p', mean over p)                              1 / number of places that remain
  experts                                plain means, pooled one if under 50 places                each scaled to the same mean row length
  weights of the experts                 recall@10 over the whole vocabulary on reading tasks      telling the concept's own values apart (they see the concept's sentences)
  clusters                               k-means++, 100 rounds, exact PCA                          random start, 25 rounds, approximate PCA
  rules of the backward pass             norm constant, activation as a slope, half to each factor   the same
  words                                  whole map, every word                                     rows of the words needed"""
import json, os, sys
import torch
from shapes.lens import E, LEN, SKIP, relevance, swap, texts, weigh
from shapes.record import HERE
from shapes.steer import Bench, Lab, better
import contextlib

KNOBS = (1, 2, 4, 8, 16)


def gradients(lab, W, X, rules, layers, last_too, batch=8):
    """sum over the places p' >= p of d(W h_last[p']) / d h_l[p], for p in [SKIP, LEN - 1): {layer: [words, texts, places, width]}, and the states"""
    m = lab.m; [p.requires_grad_(False) for p in m.parameters()]; hold = {}; G, S = [], []; to = None if last_too else -1
    hooks = [l.register_forward_hook(lambda _, __, o, i=i: hold.__setitem__(i, o[0] if isinstance(o, tuple) else o)) for i, l in enumerate(lab.L)] + [m.model.embed_tokens.register_forward_hook(lambda _, __, o: o.requires_grad_(True))]
    try:
        with (relevance(m.model) if rules else contextlib.nullcontext()), torch.enable_grad():
            for at in range(0, len(X), batch):
                m.model(X[at:at + batch], use_cache=False); H = [hold[l] for l in layers]; last = hold[len(lab.L) - 1].float()
                G.append(torch.stack([torch.stack([q.float()[:, SKIP:-1].half() for q in torch.autograd.grad((last[:, SKIP:to] @ w).sum(), H, retain_graph=j < len(W) - 1)]).cpu() for j, w in enumerate(W)], 1)); S.append(torch.stack([h[:, SKIP:-1].detach().float().cpu() for h in H])); hold.clear(); del H, last
    finally: [h.remove() for h in hooks]
    G, S = torch.cat(G, 2), torch.cat(S, 1); return {l: G[i].float() for i, l in enumerate(layers)}, {l: S[i] for i, l in enumerate(layers)}


def same(model, src):
    sys.path.insert(0, src)
    from jlens.hf import from_hf
    from workspace_lens.config import LensConfig
    from workspace_lens.fitting.jacobian_fitting import LensTrainer
    from workspace_lens.lrp import apply_lrp_rules_for_mode
    lab = Lab(model); ly = [3, 11, 17]; words = [lab.tok.encode(w, add_special_tokens=False)[0] for w in (" March", " April", " happy", " sad")]; W = lab.m.lm_head.weight[torch.tensor(words, device=0)].float(); t = lab.tok.decode(texts(lab.tok, 2)[1]); M = from_hf(lab.m, lab.tok); x = M.encode(t, max_length=LEN); O = {}
    T = LensTrainer(LensConfig(model, "audit", source_layers=ly, jacobian_rows_per_pass=16, max_seq_len=LEN, skip_first_n_positions=SKIP), M, [t])
    for rules in (False, True):
        with apply_lrp_rules_for_mode(M, "rlens") if rules else contextlib.nullcontext(): J, n, k = T.fit_step(t)
        for last_too in (False, True):
            G, _ = gradients(lab, W, x.cuda().reshape(1, -1), rules, ly, last_too)
            for l in ly: a, b = (W.cpu() @ J[l]).double(), G[l][:, 0].double().mean(1); O[f"{'J++' if rules else 'J'} layer {l}, last place {'in' if last_too else 'out'}"] = [round(float(torch.cosine_similarity(a, b).min()), 4), round(float((b.norm(dim=1) / a.norm(dim=1)).mean()), 3)]
    print(f"{model}: {n} tokens, {k} places; lowest cosine of the rows, ratio of lengths"); [print("  ", a, b) for a, b in O.items()]; d = f"{HERE}/results/phase3/{model.split('/')[-1]}"; os.makedirs(d, exist_ok=True); json.dump(O, open(f"{d}/lens_same.json", "w"), indent=1)


def clusters(x, seed, k=E, dim=64, rounds=100):
    """theirs: unit length, centred, PCA, k-means++"""
    g = torch.Generator(device=0).manual_seed(seed); x = x.cuda(); x = x / x.norm(dim=1, keepdim=True); x = x - x.mean(0); p = x @ torch.linalg.eigh(x.T @ x)[1][:, -dim:]; c = p[torch.randint(len(p), (1,), generator=g, device=0)]
    for _ in range(k - 1): c = torch.cat([c, p[torch.multinomial(torch.cdist(p, c).min(1).values.square().clamp(min=1e-12), 1, generator=g)]])
    for _ in range(rounds): a = torch.cdist(p, c).argmin(1); c = torch.stack([p[a == i].mean(0) if (a == i).any() else c[i] for i in range(k)])
    return a


def swaps(model, names):
    lab = Lab(model); X = texts(lab.tok).cuda(); left = (LEN - torch.arange(SKIP, LEN - 1)).float()[None, None, :, None]; d = f"{HERE}/results/phase3/{model.split('/')[-1]}"; os.makedirs(d, exist_ok=True)
    for name in names.split(","):
        B = Bench(lab, name); W = lab.m.lm_head.weight[torch.tensor(B.words, device=0)].float(); O = {}; G = {(r, e): gradients(lab, W, X, r, B.layers, e) for r, e in ((False, False), (True, False), (True, True))}; cen = lambda v: v - v.mean(0); cos = lambda a, b: round(float(torch.cosine_similarity(cen(a), cen(b)).mean()), 3)
        for l in B.layers:
            a, b, c = (G[k][0][l] for k in ((True, False), (True, True), (False, False))); flat = lambda g: g.flatten(1, 2).mean(1); O[f"rows, layer {l}"] = {"J++ rules: divided against not": cos(flat(a), flat(a / left)), "last place in against out": cos(flat(a), flat(b)), "both, as in lens.py": cos(flat(a), flat(b / left)), "J: divided against not": cos(flat(c), flat(c / left)), "J++ rules against J": cos(flat(a), flat(c))}
        print(name, *(f"\n   {k} {v}" for k, v in O.items()), flush=True)
        def lens(kind, seed):
            V = {}
            for l in B.layers:
                last = kind == "ours"; g, x = G[True, last][0][l], G[True, last][1][l]; g = (g / left if kind in ("ours", "upstream, divided") else g).flatten(1, 2).cuda(); x = x.flatten(0, 1)
                if kind == "pooled": V[l] = g.mean(1); continue
                a = clusters(x, seed); C = torch.stack([g[:, a == i].mean(1) if (a == i).sum() >= 50 else g.mean(1) for i in range(E)])
                if kind == "ours": C = C / C.norm(dim=2, keepdim=True).mean(1, keepdim=True).clamp_min(1e-9)
                else: C = C / C.norm(dim=2).mean()                                        # one factor for all experts: changes nothing but the step size of the weight search
                V[l] = weigh(C, B.H[:, :, l])
            return V
        for kind in ("ours", "upstream", "upstream, divided", "pooled"):
            R = []
            for seed in (0,) if kind == "pooled" else (0, 1, 2):
                V = lens(kind, seed); ed = lambda l, k: (lambda e: lambda h, v: e(h, v, B.nxt))(swap(V[l], k)); _, l, k = max([(B.judge("val", l, ed(l, k)), l, k) for l in B.layers for k in KNOBS], key=better); r = B.judge("test", l, ed(l, k)); R.append(dict(clean=r["clean"], kept=r["kept"], layer=l, knob=k))
            O[f"swaps, {kind}"] = R; print("  ", f"{kind:18s}", "clean", [round(r["clean"], 2) for r in R], "layer, knob", [(r["layer"], r["knob"]) for r in R], flush=True)
        json.dump(O, open(f"{d}/lens_{name}.json", "w"), indent=1); del G


if __name__ == "__main__": dict(same=same, swaps=swaps)[sys.argv[1]](*sys.argv[2:])
