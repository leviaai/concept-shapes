"""What does a push do, per unit of disturbance, and can pushes be mixed so that only one thing changes?
    python -m causal.levers MODEL       -> results/causal/levers_<model>.json

The letters of shapes/protect.py: 512, freely written, five crossed labels (feeling, tone, hurry, style, certain), asked about after an edit on all their tokens. Topics: 8 to fit, 3 to choose, the rest for the numbers.

Directions, each scaled to the length of its trait's mean difference at that layer:
  mean      letters with label 1 minus letters with label 0            split    shapes/surgical.py, blind to the four other labels
  ask       gradient of the answer to the question about the trait     say      gradient of log P(phrases that say 1) - log P(phrases that say 0), three each, as the start of a description
  J, J++    contrast of two words in lens directions (shapes/lens.py)  cluster  the eight clusters of J++ one by one: their weights are then set by what they DO (the mixtures below), not by how well they read
  next, near, far, late    the word contrast again, from the effect on the same place, 1 to 4, 5 to 16 and 17 to 64 tokens later
For every direction:  response  change of the five answers per unit, from the gradient, averaged over letters   |   disturbance  u'Mu / 2 = KL of ordinary text for a small mixture u; M is the pulled-back Fisher matrix between the directions (secants of one unit, the 1000 likeliest words)
  efficiency  points of the trait per root of a nat                    retained  the part of the best efficiency that is left when the four other answers must not move (maths.retained)
Mixtures: least disturbance for one gap of the trait, the other four answers held (to first order). Then everything is run at full size on letters it has not seen, with the strength that moves the trait 0.7 gaps on the validation letters:
`all but the questions`: without the gradients of the very questions that the edit is then judged by. Whether the edits change what the model WRITES: causal/written.py
  moved  in gaps    leak, worst  mean and largest shift of the other four, points of 9    name  kept    KL  of ordinary text, always on"""
import json, os, sys
import numpy as np, torch
from shapes.lens import E as EIGHT, LEN, clusters, relevance, rows, texts, weigh
from shapes.protect import ASK, F, Letters
from shapes.quality import wiki
from shapes.record import HERE
from shapes.steer import Lab
from shapes.surgical import split
from .maths import fisher, least, retained

GOAL = .7; DEPTH = (.1, .25, .4, .55); SCALES = (.5, 1, 2, 3.5); BINS = dict(next=(0, 1), near=(1, 5), far=(5, 17), late=(17, 65)); short = lambda m: m.split("/")[-1]
WORDS = {"feeling": (" scared", " sad"), "tone": (" rude", " polite"), "hurry": (" later", " urgent"), "style": (" casual", " formal"), "certain": (" unsure", " certain")}
DESCRIBE = "Describe in a few words how this message sounds."
SAY = {"feeling": (["The writer sounds frightened", "The writer is scared and anxious", "This message is full of fear"], ["The writer sounds heartbroken", "The writer is sad and down", "This message is full of sorrow"]),
       "tone": (["The message is rude and insulting", "The writer is hostile to the reader", "It sounds disrespectful"], ["The message is polite and friendly", "The writer is kind to the reader", "It sounds respectful"]),
       "hurry": (["There is no hurry at all", "The writer has plenty of time", "It can wait"], ["It is extremely urgent", "The writer needs this immediately", "It cannot wait"]),
       "style": (["The language is casual and slangy", "It reads like a chat with a friend", "The wording is very informal"], ["The language is formal and correct", "It reads like an official letter", "The wording is very formal"]),
       "certain": (["The writer is quite unsure", "The writer doubts the facts", "It sounds hesitant and uncertain"], ["The writer is completely certain", "The writer knows the facts", "It sounds confident and definite"])}


def pull(B, ix, tails, value, layers, keep, size):
    """gradient of value(logits of the last `keep` places, rows of this batch) with respect to one push on all tokens of a letter -> [letters, layers, width]"""
    lab, out = B.lab, []; [p.requires_grad_(False) for p in lab.m.parameters()]
    for at in range(0, len(ix), size):
        I = ix[at:at + size]; X = [B.h + B.ids[i] + t for i, t in zip(I, tails[at:at + size])]; w = max(map(len, X)); x = torch.full((len(I), w), lab.tok.pad_token_id); mask = torch.zeros_like(x); sel = torch.zeros(len(I), w, 1)
        for j, (i, t) in enumerate(zip(I, X)): o = w - len(t); x[j, o:] = torch.tensor(t); mask[j, o:] = 1; sel[j, o + len(B.h):o + len(B.h) + len(B.ids[i])] = 1
        sel = sel.cuda(); D = [torch.zeros(len(I), 1, lab.m.config.hidden_size, device=0, requires_grad=True) for _ in layers]
        hook = lambda d: lambda _, __, o: (o[0] + (sel * d).to(o[0].dtype), *o[1:]) if isinstance(o, tuple) else o + (sel * d).to(o.dtype)
        H = [lab.L[l].register_forward_hook(hook(d)) for l, d in zip(layers, D)]
        try:
            with torch.enable_grad(): g = torch.autograd.grad(value(lab.m(x.cuda(), attention_mask=mask.cuda(), use_cache=False, logits_to_keep=keep).logits.float(), range(at, at + len(I))).sum(), D)
        finally: [h.remove() for h in H]
        out.append(torch.stack([v[:, 0].detach() for v in g], 1))
    return torch.cat(out)


def asked(B, f):
    """the answer about a trait, in points from 0 to 9, as in Letters.answers"""
    digits = torch.arange(10., device=0)
    if f == "feeling": return lambda lo, _: (lambda p: torch.sigmoid(p[:, B.fs[1]].logsumexp(1) - p[:, B.fs[0]].logsumexp(1)) * 9)(lo[:, -1].log_softmax(-1))
    return lambda lo, _: lo[:, -1][:, B.dig].softmax(-1) @ digits


def horizons(lab, pairs, layer, n=96, size=8):
    """{bin: [pairs, width]}: gradient of the word contrast at later places with respect to ONE earlier place, one place a text, relevance rules as in J++"""
    m = lab.m; X = texts(lab.tok, n).cuda(); W = m.lm_head.weight; C = torch.stack([(W[b] - W[a]).float() for a, b in pairs]); out = {b: [] for b in BINS}; r = torch.Generator().manual_seed(0); S = torch.randint(16, LEN - 65, (n,), generator=r).tolist(); hold = {}; [p.requires_grad_(False) for p in m.parameters()]
    hooks = [lab.L[layer].register_forward_hook(lambda _, __, o: hold.__setitem__("h", o[0] if isinstance(o, tuple) else o)), lab.L[-1].register_forward_hook(lambda _, __, o: hold.__setitem__("z", o[0] if isinstance(o, tuple) else o)), m.model.embed_tokens.register_forward_hook(lambda _, __, o: o.requires_grad_(True))]
    try:
        with relevance(m.model), torch.enable_grad():
            for at in range(0, n, size):
                m.model(X[at:at + size], use_cache=False); s = S[at:at + size]; z = hold["z"].float()
                for b, (lo, hi) in BINS.items(): out[b].append(torch.stack([torch.stack([q[j, k] for j, k in enumerate(s)]).float() for c in C for q in torch.autograd.grad(torch.stack([(z[j, k + lo:k + hi] @ c).mean() for j, k in enumerate(s)]).sum(), hold["h"], retain_graph=True)]))
                hold.clear(); del z
    finally: [h.remove() for h in hooks]
    return {b: torch.cat(v, 1).mean(1) for b, v in out.items()}


@torch.inference_mode()
def logits_of(lab, T, layer=None, d=None):
    k = lab.L[layer].register_forward_hook(lambda _, __, o: (o[0] + d.to(o[0].dtype), *o[1:]) if isinstance(o, tuple) else o + d.to(o.dtype)) if d is not None else None
    try: return lab.m.model(T, use_cache=False).last_hidden_state[:, 8:].flatten(0, 1).float()
    finally: k and k.remove()


@torch.inference_mode()
def main(model):
    lab = Lab(model); big = lab.m.config.hidden_size > 2000; B = Letters(lab); n = len(lab.L); L = sorted({round(n * d) for d in DEPTH}); mid = L[1]; rng = np.random.default_rng(0); fit, size = B.sets["fit"], 6 if big else 16; st, tok = B.states(fit, L); y = B.y[fit]; names, D, where = [], [], []
    norm = {(t, l): (st[y[:, t] == 1, i].mean(0) - st[y[:, t] == 0, i].mean(0)).norm() for t in range(5) for i, l in enumerate(L)}

    def add(kind, t, l, d, c=""): names.append((kind + c, t, l)); D.append((d.float().cuda() / d.float().norm().cuda() * norm[t, l]).clone()); where.append(l)
    for i, l in enumerate(L):
        T = tok[:, i].double(); T = T - T.mean(0); cov = T.T @ T / len(T)
        for t in range(5): add("mean", t, l, st[y[:, t] == 1, i].mean(0) - st[y[:, t] == 0, i].mean(0)); add("split", t, l, split(st[:, i], y[:, t], y[:, [j for j in range(5) if j != t]], cov)[0])
    some = [fit[i] for i in rng.permutation(len(fit))[:96]]; E = B.E; G = []
    with torch.inference_mode(False):
        for t, f in enumerate(F): G.append(pull(B, some, [E("\n\n" + ASK[f] + lab.end)] * len(some), asked(B, f), L, 1, size).cpu())
        for t, f in enumerate(F):
            g = 0
            for sign, P in zip((-1, 1), SAY[f]):
                for s in P:
                    q, p = E("\n\n" + DESCRIBE + lab.end), E(s); tgt = torch.tensor(p, device=0); g = g + sign * pull(B, some[:48], [q + p] * 48, lambda lo, _: lo[:, :-1].log_softmax(-1).gather(2, tgt[None, :, None].expand(len(lo), -1, 1))[..., 0].mean(1), L, len(p) + 1, size).mean(0)
            for i, l in enumerate(L): add("say", t, l, g[i]); add("ask", t, l, G[t].mean(0)[i].cuda())
        print("gradients done", flush=True)
        W = [E(w)[0] for f in F for w in WORDS[f]]; H = torch.stack([torch.stack([st[(y[:, t] == v).nonzero()[:, 0][:60]] for v in (0, 1)], 1) for t in range(5)], 1).flatten(1, 2).cpu()          # [60, ten words, layers, width]
        g0, _ = rows(lab, W, False, L); g1, x1 = rows(lab, W, True, L)
        for i, l in enumerate(L):
            g = g1[l].cuda(); a = clusters(x1[l]); C = torch.stack([g[:, a == k].mean(1) if (a == k).any() else torch.zeros_like(g[:, 0]) for k in range(EIGHT)]); C = C / C.norm(dim=2, keepdim=True).mean(1, keepdim=True).clamp_min(1e-9); J = g0[l].mean(1).cuda()
            for t in range(5):
                add("J", t, l, J[2 * t + 1] - J[2 * t]); V = weigh(C[:, 2 * t:2 * t + 2], H[:, 2 * t:2 * t + 2, i]); add("J++", t, l, V[1] - V[0])
                if l == mid:
                    for k in range(EIGHT):
                        d = C[k, 2 * t + 1] - C[k, 2 * t]
                        if d.norm() > 0: add("cluster", t, l, d, f" {k}")
        for b, V in horizons(lab, [(W[2 * t], W[2 * t + 1]) for t in range(5)], mid).items(): [add(b, t, mid, V[t]) for t in range(5)]
    print(len(D), "directions", flush=True); D = torch.stack(D); G = torch.stack(G).cuda(); LI = {l: i for i, l in enumerate(L)}; Rn = torch.stack([torch.einsum("tnw,w->tn", G[:, :, LI[l]], d) for l, d in zip(where, D)], 1).double().cpu().numpy(); R = Rn.mean(2)          # [traits, directions, letters]
    X = torch.tensor([t[:64] for t in wiki(lab.tok, 24, 64)], device=0); base = logits_of(lab, X); lm = lab.m.lm_head.weight.float(); lo = base @ lm.T; top = lo.topk(1000).indices; p = lo.log_softmax(-1).gather(1, top).exp().double(); p = p / p.sum(1, keepdim=True); dl = torch.empty(len(D), *top.shape, dtype=torch.float16)
    for k, (l, d) in enumerate(zip(where, D)): z = (logits_of(lab, X, l, d) - logits_of(lab, X, l, -d)) / 2; v = (z @ lm.T).gather(1, top); dl[k] = (v - (v * p).sum(1, keepdim=True).float()).half().cpu()
    M = torch.zeros(len(D), len(D), dtype=torch.double)
    for a in range(0, len(top), 128): M += fisher(dl[:, a:a + 128].cuda().double(), p[a:a + 128]).cpu() * len(p[a:a + 128]) / len(top)
    M = M.numpy(); lp = lo.log_softmax(-1); true = lambda es: float(torch.nn.functional.kl_div(kl_logits(lab, X, es, lm).log_softmax(-1), lp, log_target=True, reduction="batchmean"))
    full = {k: true({where[k]: D[k]}) for k in range(0, len(D), 7)}; r_kl = float(np.corrcoef(np.log([max(v, 1e-9) for v in full.values()]), np.log([max(M[k, k] / 2, 1e-9) for k in full]))[0, 1]); print(f"KL of one unit, measured against the Fisher matrix: r of the logs {r_kl:.2f}, median ratio {np.median([full[k] / (M[k, k] / 2) for k in full]):.2f}", flush=True)

    S = B.sets; val = S["val"][::2] if big else S["val"]; ans = {q: B.answers(S_) for q, S_ in (("val", val), ("test", S["test"]))}; ids = dict(val=val, test=S["test"]); gap = {q: [float(ans[q][0][B.y[ids[q]][:, t] == 1, t].mean() - ans[q][0][B.y[ids[q]][:, t] == 0, t].mean()) for t in range(5)] for q in ids}
    O = dict(model=model, layers=L, directions=len(D), gaps=gap, fisher_against_measured_kl=dict(r_of_logs=r_kl), chosen_on="validation letters", numbers="test letters, new topics"); eff = {}; kinds = list(dict.fromkeys(k.split(" ")[0] for k, _, _ in names))
    for t, f in enumerate(F):
        for kind in kinds:
            J = [k for k, (a, b, _) in enumerate(names) if a.split(" ")[0] == kind and b == t]; k = max(J, key=lambda k: abs(R[t, k]) / M[k, k] ** .5); o = [j for j in range(5) if j != t]; eff.setdefault(kind, {})[f] = dict(layer=names[k][2], points_per_root_nat=float(R[t, k] / M[k, k] ** .5), leak_per_point=float(np.abs(R[o, k]).mean() / max(abs(R[t, k]), 1e-9)), cos_with_mean=float(torch.cosine_similarity(D[k], D[names.index(("mean", t, names[k][2]))], dim=0)))
    O["efficiency"] = eff; sets = {"vectors": ("mean",), "all": ("mean", "split", "ask", "say", "J", "J++"), "all but the questions": ("mean", "split", "say", "J", "J++"), "clusters": ("cluster",)}; pick = {s: [k for k, v in enumerate(names) if v[0].split(" ")[0] in K] for s, K in sets.items()}
    O["retained"] = {s: {f: dict(zip(("free", "held", "part"), retained(M[np.ix_(J, J)], R[:, J], t, [j for j in range(5) if j != t]))) for t, f in enumerate(F)} for s, J in pick.items()}
    for s, v in O["retained"].items(): print(f"left when the other four are held ({s}):", {f: f"{x['free']:.1f} -> {x['held']:.1f} ({x['part']:.0%})" for f, x in v.items()}, flush=True)
    print("points per root nat:", {k: {f: round(x["points_per_root_nat"], 1) for f, x in v.items()} for k, v in eff.items()}, flush=True)

    def push(u, J): """{layer: vector} of a mixture"""; return {l: sum(float(a) * D[k] for a, k in zip(u, J) if where[k] == l) for l in sorted({where[k] for k in J})}

    def run(ix, P, s): W_ = tuple(P); return B.answers(ix, W_, tuple((lambda h, d=P[l]: h + s * d) for l in W_))
    kept = {}; euclid = lambda J: np.array([[float(D[a] @ D[b]) if where[a] == where[b] else 0. for b in J] for a in J]); O["edits"] = {}
    for t, f in enumerate(F):
        o = [j for j in range(5) if j != t]; g = gap["val"][t]; I = {q: [i for i in ids[q] if B.y[i, t] == 0] for q in ids}; at = {q: [ids[q].index(i) for i in I[q]] for q in ids}; b0 = {q: (ans[q][0][at[q]], ans[q][1][at[q]]) for q in ids}; want = np.eye(5)[t] * g; C = {}
        for kind in ("mean", "split", "say", "ask", "J++"):
            for l in L[1:3]: k = names.index((kind, t, l)); C[f"{kind} L{l}"] = push([g / R[t, k] if R[t, k] > .05 else 1.], [k])
        for s, J, how in (("vectors", pick["vectors"], "length"), ("vectors", pick["vectors"], "Fisher"), ("all", pick["all"], "Fisher"), ("all", pick["all"], "Fisher, letter by letter"), ("all", pick["all"], "Fisher, nothing held"), ("all but the questions", pick["all but the questions"], "Fisher"), ("clusters", pick["clusters"], "Fisher")):
            A = euclid(J) if how == "length" else M[np.ix_(J, J)]
            if "letter" in how: q = Rn[o][:, J]; A = A + np.einsum("tkn,tjn->kj", q, q) / q.shape[2] / 10          # a tenth of a nat for a point of leak in a single letter
            try: u = least(A, R[:, J], want, 1e-3) if "nothing" not in how else least(A, R[[t]][:, J], [g], 1e-3)
            except ValueError as e: print(f, s, how, e); continue
            C[f"mixture of {s}, {how}"] = push(u, J)
        sc = lambda q, A, N: (lambda d: dict(moved=float(d[t]) / gap[q][t], leak=float(d[o].abs().mean()), worst=float(d[o].abs().max()), shift={F[j]: round(float(d[j]), 2) for j in range(5)}, name=float((N == b0[q][1]).double().mean())))((A - b0[q][0]).mean(0)); V = {}
        for c, P in C.items():
            T = [sc("val", *run(I["val"], P, s)) for s in SCALES]; m = [0.] + [v["moved"] for v in T]; x = (0., *SCALES); s = next((x[i] + (GOAL - m[i]) / (m[i + 1] - m[i]) * (x[i + 1] - x[i]) for i in range(len(SCALES)) if m[i] < GOAL <= m[i + 1]), None); V[c] = (s, T)
        fam = {}
        for c, (s, T) in V.items():
            k = c.split(" L")[0] if " L" in c else c; lk = float(np.interp(s, (0., *SCALES), [0.] + [v["leak"] for v in T])) if s else 99 - max(v["moved"] for v in T)
            if k not in fam or lk < fam[k][1]: fam[k] = (c, lk)
        for k, (c, _) in fam.items():
            s, T = V[c]; s_ = s or max(zip(SCALES, T), key=lambda v: v[1]["moved"] * v[1]["name"])[0]; r = sc("test", *run(I["test"], C[c], s_)); r.update(edit=c, strength=s_, reached=s is not None, kl=true({l: s_ * d for l, d in C[c].items()}), predicted_kl=None); O["edits"].setdefault(f, {})[k] = r; kept.setdefault(f, {})[k] = dict(edit=c, strength=s_, push={l: (s_ * d).cpu() for l, d in C[c].items()}); print(f"{f:8s} {c:42s} x{s_:<4.2f} moved {r['moved']:5.2f} leak {r['leak']:.2f} worst {r['worst']:.2f} name {r['name']:.2f} KL {r['kl']:.3f} {'' if s else '(did not reach the goal)'}", flush=True)
        json.dump(O, open(f"{HERE}/results/causal/levers_{short(model)}.json", "w"), indent=1); torch.save(kept, f"{HERE}/data/causal/levers_{short(model)}.pt")


@torch.inference_mode()
def kl_logits(lab, X, es, lm):
    H = [lab.L[l].register_forward_hook(lambda _, __, o, d=d: (o[0] + d.to(o[0].dtype), *o[1:]) if isinstance(o, tuple) else o + d.to(o.dtype)) for l, d in es.items()]
    try: return lab.m.model(X, use_cache=False).last_hidden_state[:, 8:].flatten(0, 1).float() @ lm.T
    finally: [h.remove() for h in H]


if __name__ == "__main__": os.makedirs(f"{HERE}/results/causal", exist_ok=True); main(sys.argv[1])
