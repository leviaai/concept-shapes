"""What does an edit cost in nats, from texts that are already written and rated (fit and calibration split of the benchmark).
    python -m causal.cost MODEL       -> results/causal/cost_<model>.json

  N1  Can the safe strength be forecast without writing a text? The pilot found, for each concept, layer and sign, how far a push can go before a judge sees damage. Here: the strength at which the same push costs k nats a token on UNSTEERED answers.
      k is fitted on three concepts and tested on the fourth. Against: one strength for all, one length of the push for all, one length in shares of the state's length for all. Small = from the curvature at zero alone (Fisher), full = from the KL at the strength itself
  E9  Sequence KL of the steered answers (sum over tokens of KL(steered || plain) at the temperature of writing, without the cut at top_p) against the least KL with which the chance of a high (>= 7) or low (<= 2) degree can go from p to q (maths.bound, on averages over sources: valid because KL is convex in both arguments).
      p and q are shares of 32 texts, with one half added to each count"""
import json, os, sys
import numpy as np, torch
from behave.fit import bases, damage, safe
from behave.items import CONCEPTS
from behave.run import Bench, folder, rated, text_sha
from shapes.record import HERE
from .maths import bound

T = .7; short = lambda m: m.split("/")[-1]; GRID = (.5, 1, 2, 4, 6, 8, 12, 16)


@torch.inference_mode()
def costs(b, rows, layer, D, strengths):
    """rows: dict(body, text); strengths: per row a list of numbers, one per answer token, or one number -> sum of KL over the answer's tokens, and the tokens"""
    lab, W = b.lab, b.lab.m.lm_head.weight; X = [(b.ids(r["body"]), lab.enc(r["text"])) for r in rows]; order = sorted(range(len(X)), key=lambda i: len(X[i][0]) + len(X[i][1])); out = [None] * len(X)
    for at in range(0, len(X), 24):
        ix = order[at:at + 24]; w = max(len(X[i][0]) + len(X[i][1]) for i in ix); x = torch.full((len(ix), w), lab.tok.pad_token_id); m = torch.zeros_like(x); sel = torch.zeros(len(ix), w, dtype=torch.bool); add = torch.zeros(len(ix), w)
        for j, i in enumerate(ix): q, a = X[i]; o = w - len(q) - len(a); x[j, o:] = torch.tensor(q + a); m[j, o:] = 1; sel[j, w - len(a):] = True; s = strengths[i]; add[j, w - len(a):] = torch.tensor(s if isinstance(s, list) else [s] * len(a)).float()
        x, m, sel, add = x.cuda(), m.cuda(), sel.cuda(), add.cuda(); pos = (m.cumsum(-1) - 1).clamp(min=0); f = lambda: lab.m.model(x, attention_mask=m, position_ids=pos, use_cache=False).last_hidden_state[sel]; p = f()

        def hook(_, __, o): h = o[0] if isinstance(o, tuple) else o; h += (add[..., None] * D).to(h.dtype); return o
        k = lab.L[layer].register_forward_hook(hook)
        try: q = f()
        finally: k.remove()
        kl = torch.cat([(lambda a, c: (a.exp() * (a - c)).sum(-1))(((q[i:i + 256] @ W.T).float() / T).log_softmax(-1), ((p[i:i + 256] @ W.T).float() / T).log_softmax(-1)) for i in range(0, len(p), 256)]); at_ = 0
        for i in ix: n = len(X[i][1]); out[i] = (float(kl[at_:at_ + n].sum()), n); at_ += n
    return out


def forecast(b):
    """N1"""
    R = rated(b.model, "pilot"); B = bases(R); text = {text_sha(json.loads(l)["text"]): json.loads(l)["text"] for l in open(f"{folder(b.model)}/pilot.jsonl")}; src = {d["id"]: d for d in b.items}; P = []
    for c in CONCEPTS:
        ids = sorted({r["id"] for r in R if r["concept"] == c and r["method"] == "push"}); d0 = np.mean([v for i in ids if (v := damage(B[i, 1], B[i, 0])) is not None]); plain = [dict(body=b.body(src[i]), text=text[B[i, s]["text_sha"]]) for i in ids for s in (0, 1)]
        for l in sorted({r["layer"] for r in R if r["method"] == "push"}):
            D = b.parts[c][l]["D"].float().cuda(); K = {}; resp = {}
            for u in sorted({r["u"] for r in R if r["method"] == "push"}):
                Q = [r for r in R if r["concept"] == c and r["method"] == "push" and r["layer"] == l and r["u"] == u]; d = [v for r in Q if (v := damage(r, B[r["id"], 0])) is not None]
                if d: resp[u] = dict(damage=float(np.mean(d)), english=float(np.mean([r["english"] for r in Q if r["english"] is not None])))
            with torch.inference_mode(): norm = float(torch.cat([t[0] for t in __import__("shapes.idea", fromlist=["run"]).run(b.lab, [(h + e, len(h), len(h) + len(e)) for r in plain for h, e in [(b.ids(r["body"]), b.lab.enc(r["text"]))]], grab=[l], tokens=True)[1]]).float().norm(dim=1).mean())
            for sign in (-1, 1):
                if not any(u * sign > 0 for u in resp): continue
                for u in (.25, *GRID): C = costs(b, plain, l, D, [sign * u] * len(plain)); K[u] = sum(v[0] for v in C) / sum(v[1] for v in C)
                lim = safe(resp, d0, sign); top = max(abs(u) for u in resp if u * sign > 0); P.append(dict(concept=c, layer=l, sign=sign, limit=abs(lim), censored=abs(lim) >= top, kl=K, length=float(D.norm()), state=norm))
    inv = lambda K, k: float(np.exp(np.interp(np.log(k), np.log([max(v, 1e-9) for v in np.maximum.accumulate(list(K.values()))]), np.log(list(K)))))
    O = {}; ks = np.exp(np.linspace(np.log(.005), np.log(2), 60)); ways = {"one strength": lambda p: 1., "one length": lambda p: 1 / p["length"], "one share of the state's length": lambda p: p["state"] / p["length"], "nats, small": lambda p: (p["kl"][.25] / .0625) ** -.5, "nats, full": None}
    for w, f in ways.items():
        E, pr = [], []
        for c in CONCEPTS:
            tr, te = [p for p in P if p["concept"] != c], [p for p in P if p["concept"] == c]
            if f: a = np.median([np.log(p["limit"] / f(p)) for p in tr]); g = lambda p: f(p) * np.exp(a)
            else: k = min(ks, key=lambda k: np.median([abs(np.log(inv(p["kl"], k) / p["limit"])) for p in tr])); g = lambda p: inv(p["kl"], k)
            E += [abs(np.log(g(p) / p["limit"])) for p in te]; pr += [(g(p), p["limit"]) for p in te]
        pr = np.log(np.array(pr)); O[w] = dict(median_factor=float(np.exp(np.median(E))), worst_quarter=float(np.exp(np.quantile(E, .75))), r=float(np.corrcoef(pr.T)[0, 1]) if pr[:, 0].std() > 1e-9 else None); print(f"limit forecast from {w:32s} typically off by a factor {O[w]['median_factor']:.2f}, a quarter by more than {O[w]['worst_quarter']:.2f}, r {O[w]['r']}", flush=True)
    return dict(split="fit", limits=len(P), at_the_end_of_the_grid=sum(p["censored"] for p in P), ways=O, points=P)


def price(b):
    """E9"""
    src = {d["id"]: d for d in b.items}; O = {}; J = {}
    for s in ("calibrate", "stretch"):
        for r in rated(b.model, s): J[r["text_sha"]] = r["y"]
    rows = [r for s in ("calibrate", "stretch") for l in open(f"{folder(b.model)}/{s}.jsonl") if not (r := json.loads(l)).get("copy") and r["method"] in ("none", "curve", "gate always")]; off = 0
    for c in CONCEPTS:
        R = [dict(r, y=J.get(text_sha(r["text"])), body=b.body(src[r["id"]])) for r in rows if r["concept"] == c]; R = [r for r in R if r["y"] is not None]; l = R[0]["layer"]; base = [r for r in R if r["method"] == "none"]; y0 = np.array([r["y"] for r in base]); O[c] = {}
        for way, u in sorted({(r["method"], r["u"]) for r in R if r["method"] != "none"}):
            Q = [r for r in R if r["method"] == way and r["u"] == u]; S = []
            for r in Q: n = len(b.lab.enc(r["text"])); t = r["trace"]["u"]; off += n != len(t); S.append((t + [t[-1] if t else 0.] * n)[:n])
            C = costs(b, Q, l, b.parts[c][l]["D"].float().cuda(), S); y = np.array([r["y"] for r in Q]); up = u > 0; f = lambda v: (float(((v >= 7) if up else (v >= 0) & (v <= 2)).sum()) + .5) / (len(v) + 1); p, q = f(y0), f(y); kl = float(np.mean([v[0] for v in C])); O[c][f"{way} {u:+.2f}"] = dict(n=len(Q), nats=kl, per_token=sum(v[0] for v in C) / max(sum(v[1] for v in C), 1), event=">= 7" if up else "0 to 2", p=p, q=q, least=bound(p, q) if (q - p) > 0 else 0., degree=float(np.mean(np.where(y < 0, 4.5, y))))
        print(c, "nats spent / least:", {k: f"{v['nats']:.0f} / {v['least']:.2f} ({v['p']:.2f} -> {v['q']:.2f})" for k, v in O[c].items()}, flush=True)
    return dict(split="calibration", texts_whose_tokens_changed_length=off, **O)


if __name__ == "__main__":
    b = Bench(sys.argv[1]); os.makedirs(f"{HERE}/results/causal", exist_ok=True); O = dict(model=sys.argv[1], price=price(b)); O["limits"] = forecast(b); json.dump(O, open(f"{HERE}/results/causal/cost_{short(sys.argv[1])}.json", "w"), indent=1)
