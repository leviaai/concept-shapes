"""The same push, made in other ways. Calibration sources of the benchmark, the benchmark's own block, gate and strengths; only the way of writing changes.
    python -m causal.ways write MODEL     data/causal/<model>/ways.jsonl;  then  python -m causal.options judge MODEL ways  (everything is rated);  then  python -m causal.ways front MODEL

  add             h + u D at every token that the soft gate opens for: the benchmark's writer
  clean memory    the same push for the choice of the next token, but the keys and values that later tokens read are those of the untouched state (Kang et al., arXiv 2605.10664: steered states pile up in the cache)
  early           the same push for the first 16 tokens only
  turn            the same push at all of them, and the state gets its old length back (arXiv 2606.06735, 2602.08169)
  prompted        D is not taken from sentences but from what a request does: state under "asked for 9" minus state under the plain request, on the answers to "asked for 9", and the other way round for 0 (Heyman and Vandeputte, arXiv 2605.03907). Same length as D
  prompted, token by token    the strength of each token is read from its own state: how far a request would have moved it there (ridge), instead of the gate
  learned         a vector fitted by gradient: the answers that got the rating y become likeliest when (y - m) v is added to every token. It is asked for a degree and not for a strength; no gate
Each at three strengths to either side. Compared: how far the degree moves, and the damage where two ways move it equally far"""
import json, math, os, random, sys
import numpy as np, torch
from behave.control import Resets
from behave.fit import damage, level
from behave.items import CONCEPTS
from behave.run import Bench, Gate, Linear, folder, rated, text_sha
from behave.write import noise, pick
from shapes.idea import ridge, run
from .options import save, told, where

PARTS = (.5, 1., 1.5); DEGREES = (0, 1.5, 3, 6, 7.5, 9); N = 16; WAYS = ("add", "clean memory", "early", "turn", "prompted", "prompted, token by token", "learned")


@torch.inference_mode()
def write(b, rows, l, push, gate=None, clean=False, n=130, until=10 ** 6):
    """push(h, strength [rows], relevance [rows]) -> new state of the newest token. rows: body, id, seed, u"""
    m, tok = b.lab.m, b.lab.tok; dev = next(m.parameters()).device; X = [b.ids(r["body"]) for r in rows]; R, w = len(X), max(map(len, X)); x = torch.full((R, w), tok.pad_token_id); a = torch.zeros_like(x)
    for i, t in enumerate(X): x[i, w - len(t):] = torch.tensor(t); a[i, w - len(t):] = 1
    ids, a = x.to(dev), a.to(dev); U = noise([(r["id"], r["seed"]) for r in rows], n).to(dev); u = torch.tensor([float(r["u"]) for r in rows], device=dev); Y = [[] for _ in X]; before = [""] * R; done = torch.zeros(R, dtype=torch.bool, device=dev); S = {}; now = dict(on=False); past = None; seen = []

    def hook(_, __, o):
        h = o[0] if isinstance(o, tuple) else o
        if not now["on"]: return o
        v = h[:, -1].float()
        if not S: S.update(s=torch.zeros_like(v), g=torch.zeros_like(v), n=torch.zeros(R, device=dev), t=0)
        new = now["new"]; S["s"][new] = 0; S["n"][new] = 0; S["s"] += v; S["g"] += v; S["n"] += 1; S["t"] += 1; rel = gate(S["s"] / S["n"][:, None], S["n"], S["g"] / S["t"], torch.full((R,), float(S["t"]), device=dev)) if gate else torch.full((R,), 9., device=dev)
        k = u * ~done * (S["t"] <= until); z = push(v, k, rel); z = torch.where((k != 0)[:, None], z, v); seen.append((z - v).norm(dim=1)); h[:, -1] = z.to(h.dtype); return o
    H = b.lab.L[l].register_forward_hook(hook)
    try:
        for t in range(n):
            pos = (a.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]; f = lambda: m(ids, attention_mask=a, position_ids=pos, logits_to_keep=1, past_key_values=past, use_cache=True); now["on"] = t > 0; r = f(); past = r.past_key_values; z = pick(r.logits[:, -1], U[:, t])
            if clean and t > 0: past.crop(-1); now["on"] = False; past = f().past_key_values          # the same token once more, untouched: this is what later tokens read
            new = []
            for i, (v, d) in enumerate(zip(z.tolist(), done.tolist())):
                if d: new.append(False); continue
                if v in b.eos: done[i] = True; new.append(False); continue
                p = tok.decode([v]); Y[i].append(v); new.append(Resets.starts(before[i], p)); before[i] = (before[i] + p)[-40:]
            now["new"] = torch.tensor(new, device=dev)
            if done.all(): break
            a = torch.cat([a, torch.ones(R, 1, dtype=a.dtype, device=dev)], 1); ids = torch.where(done, torch.full_like(z, tok.pad_token_id), z)[:, None]
    finally: H.remove()
    return [dict(r, text=tok.decode(y, skip_special_tokens=True).strip(), tokens=len(y), changed=float(sum(s[i] for s in seen[:len(y)])) / max(len(y), 1)) for i, (r, y) in enumerate(zip(rows, Y))]


def prompted(b, c, l):
    """-> direction, and for each side a function state -> strength (1 on average) fitted on fit sources"""
    D = b.of(c, "fit"); O, up = {}, {}
    for s, t in ((1, 9), (-1, 0)):
        R = [b.row(d, 0, body=told(b, d, t)) for d in D]; b.go(R); st = {}
        for k, body in (("asked", lambda d: told(b, d, t)), ("plain", lambda d: b.body(d))):
            X = [(h + e, len(h), len(h) + len(e)) for d, r in zip(D, R) for h, e in [(b.ids(body(d)), b.lab.enc(r["text"]))]]
            with torch.inference_mode(): st[k] = [z[0].cuda().float() for z in run(b.lab, X, grab=[l], tokens=True)[1]]
        O[s] = (torch.cat(st["asked"]) - torch.cat(st["plain"]), torch.cat(st["plain"])); up[s] = O[s][0].mean(0)
    v = up[1] - up[-1]; e = v / v.norm()
    for s in O: d, h = O[s]; k = s * (d @ e).double(); k = k / k.mean().abs().clamp(min=1e-6); O[s] = ridge(h, k, 1., torch.ones(len(k), device=0).double()); up[s] = (float(torch.cosine_similarity(up[s], s * v, dim=0)), float(k.std()), float(torch.corrcoef(torch.stack([O[s](h).double(), k]))[0, 1]))
    return e, O, dict(cos_up=up[1][0], cos_down=up[-1][0], spread_over_tokens=[up[1][1], up[-1][1]], r_of_strength_on_fit=[up[1][2], up[-1][2]])


def learned(b, c, l, epochs=2, size=8, lr=.02, part=2):
    """v (length in units of D) and m from the rated answers of fit and calibration sources that are not among those compared here"""
    test = {d["id"] for d in b.of(c, "calibration")[:N]}; src = {d["id"]: d for d in b.items}; E = {}; lab = b.lab; [p.requires_grad_(False) for p in lab.m.parameters()]
    for s in ("pilot", "calibrate", "stretch"):
        T = {text_sha(t): t for q in open(f"{folder(b.model)}/{s}.jsonl") for t in [json.loads(q)["text"]]}
        for r in rated(b.model, s):
            if r["concept"] == c and r["id"] not in test and r["y"] is not None and r["y"] >= 0 and T[r["text_sha"]] and (r["english"] is None or r["english"] >= 7) and (r.get("kept") is None or r["kept"] >= 6): E[r["id"], r["text_sha"]] = (b.ids(b.body(src[r["id"]])), lab.enc(T[r["text_sha"]]) + [lab.tok.eos_token_id], float(r["y"]))
    E = list(E.values()); random.Random(0).shuffle(E); D = b.parts[c][l]["D"].float().cuda(); v = (D / 4.5).clone().requires_grad_(True); m = torch.tensor(float(np.mean([e[2] for e in E])), device=0, requires_grad=True); opt = torch.optim.Adam([dict(params=[v], lr=lr * float(D.norm()) / len(D) ** .5 / 4.5), dict(params=[m], lr=.05)]); L = []
    for ep in range(epochs):
        for i in range(0, len(E) - size + 1, size):
            B = E[i:i + size]; w = max(len(q) + len(a) for q, a, _ in B); x = torch.full((size, w), lab.tok.pad_token_id); k = torch.zeros_like(x); y = torch.full((size, w), -100); s = torch.zeros(size, w)
            for j, (q, a, d) in enumerate(B): e = len(q) + len(a); x[j, :e] = torch.tensor(q + a); k[j, :e] = 1; y[j, len(q):e] = torch.tensor(a); s[j, len(q):e] = 1
            s, deg = s.cuda(), torch.tensor([e[2] for e in B], device=0); hook = lab.L[l].register_forward_hook(lambda _, __, o: (lambda h: (h, *o[1:]) if isinstance(o, tuple) else h)((lambda h: h + ((deg - m)[:, None, None] * s[..., None] * v).to(h.dtype))(o[0] if isinstance(o, tuple) else o)))
            try:
                opt.zero_grad(); loss, every, whole = 0., int((y >= 0).sum()), (deg, s)
                for j in range(0, size, part):          # the batch in parts: the same gradient (sum over all tokens / their number), a quarter of the memory
                    deg, s = whole[0][j:j + part], whole[1][j:j + part]
                    with torch.enable_grad(): lo = lab.m.model(x[j:j + part].cuda(), attention_mask=k[j:j + part].cuda(), use_cache=False).last_hidden_state[:, :-1]; g = y[j:j + part, 1:].cuda(); z = torch.nn.functional.cross_entropy(lab.m.lm_head(lo[g >= 0]).float(), g[g >= 0], reduction="sum") / every; z.backward(); loss += float(z)
                opt.step()
            finally: hook.remove()
            L.append(float(loss))
    q = max(1, len(L) // 6); return v.detach(), float(m), dict(answers=len(E), steps=len(L), loss_first=float(np.mean(L[:q])), loss_last=float(np.mean(L[-q:])), cos_with_vector=float(torch.cosine_similarity(v.detach(), D, dim=0)), length=float(v.detach().norm() * 4.5 / D.norm()), middle=float(m))


def main(model):
    b = Bench(model); R, info = [], {}; soft = lambda rel: torch.sigmoid(rel / .1)[:, None]
    for c in CONCEPTS:
        q = b.set[c]; l = q["layer"]; P = b.parts[c][l]; D = P["D"].float().cuda(); gate = Gate(Linear(**P["score"]), P["limits"], 5); I = b.of(c, "calibration")[:N]; U = [q["low"] * p for p in PARTS] + [q["high"] * p for p in PARTS]; e, K, i1 = prompted(b, c, l); v, m, i2 = learned(b, c, l); info[c] = dict(prompted=dict(i1, cos_with_vector=float(torch.cosine_similarity(e, D, dim=0))), learned=i2); print(c, info[c], flush=True); V = e * D.norm()

        def strength(h, u): return torch.where(u > 0, K[1](h).float(), K[-1](h).float()).clamp(0, 3)[:, None]
        turn = lambda h, d: (h + d) * h.norm(dim=1, keepdim=True) / (h + d).norm(dim=1, keepdim=True); F = {"add": lambda h, u, r: h + u[:, None] * soft(r) * D, "turn": lambda h, u, r: turn(h, u[:, None] * soft(r) * D), "prompted": lambda h, u, r: h + u[:, None] * soft(r) * V, "prompted, token by token": lambda h, u, r: h + u[:, None] * strength(h, u) * V, "learned": lambda h, u, r: h + u[:, None] * v}; F["clean memory"] = F["early"] = F["add"]
        for w in WAYS:
            Q = [b.row(d, 0, w, u=float(t - m) if w == "learned" else u, step=(t if w == "learned" else u)) for d in I for u, t in zip(U, DEGREES)]; Q = [dict(r, asked=t) for r, t in zip(Q, [t for _ in I for t in (*[-p for p in PARTS], *PARTS)])]
            for at in range(0, len(Q), b.size): R += write(b, Q[at:at + b.size], l, F[w], None if "token" in w or w == "learned" else gate, clean=w == "clean memory", until=16 if w == "early" else 10 ** 6)
        N0 = [b.row(d, s, "none", layer=l) for d in I for s in (0, 1)]; b.go(N0); R += N0
    save(model, "ways", R); os.makedirs(where(model, "results"), exist_ok=True); json.dump(info, open(f"{where(model, 'results')}/ways_fit.json", "w"), indent=1)


def front(model, B=2000):
    """movement and damage by strength; and the damage at the same movement, read off straight lines between the strengths, differences to `add` with intervals over sources"""
    V = [json.loads(l) for l in open(f"{where(model, 'results')}/ways.jsonl")]; base = {(r["id"], r["seed"]): r for r in V if r["method"] == "none"}; T = {}
    for r in V:
        if r["method"] != "none" and r["y"] is not None and base[r["id"], 0]["y"] is not None: d = damage(r, base[r["id"], 0]); T.setdefault((r["method"], r["concept"], r["id"]), {})[r["asked"]] = (math.copysign(1, r["asked"]) * (level(r["y"]) - level(base[r["id"], 0]["y"])), d)
    chance = float(np.mean([v for (i, s), r in base.items() if s == 1 and (v := damage(r, base[i, 0])) is not None])); ids = sorted({k[1:] for k in T}); rng = np.random.default_rng(0)

    def line(w, S, side):
        """mean (movement, damage) at each strength of one side"""
        P = [(0., chance)]
        for p in PARTS: z = [T[w, *i][side * p] for i in S if (w, *i) in T and side * p in T[w, *i]]; d = [v[1] for v in z if v[1] is not None]; P.append((float(np.mean([v[0] for v in z])), float(np.mean(d))))
        return P

    def at(P, x):
        """damage at the first crossing of movement x; None if it is never reached"""
        for (a, c), (q, e) in zip(P, P[1:]):
            if a < x <= q: return c + (e - c) * (x - a) / (q - a)
    O = dict(model=model, split="calibration", judge="Mistral-5-Nano", damage_of_another_seed=chance, ways={})
    for w in WAYS:
        O["ways"][w] = dict(down=line(w, ids, -1), up=line(w, ids, 1)); E = {}
        for x in (.75, 1.5):
            real = [at(line(w, ids, s), x) for s in (-1, 1)]; ref = [at(line("add", ids, s), x) for s in (-1, 1)]; ok = [i for i in (0, 1) if real[i] is not None and ref[i] is not None]
            if not ok: E[str(x)] = None; continue
            bs = []
            for _ in range(B // 4): S = [ids[j] for j in rng.integers(0, len(ids), len(ids))]; z = [(at(line(w, S, (-1, 1)[i]), x), at(line("add", S, (-1, 1)[i]), x)) for i in ok]; z = [p - q for p, q in z if p is not None and q is not None]; bs += [float(np.mean(z))] if z else []
            E[str(x)] = dict(sides=len(ok), damage=float(np.mean([real[i] for i in ok])), against_add=float(np.mean([real[i] - ref[i] for i in ok])), low=float(np.quantile(bs, .025)) if bs else None, high=float(np.quantile(bs, .975)) if bs else None)
        O["ways"][w]["at_equal_movement"] = E; f = lambda P: " ".join(f"{a:+.1f}/{d:.2f}" for a, d in P[1:]); print(f"{w:26s} down {f(O['ways'][w]['down'])} | up {f(O['ways'][w]['up'])} | damage at equal movement, against add: " + "  ".join(f"{x}: " + ("not reached" if v is None else f"{v['against_add']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]") for x, v in E.items()), flush=True)
    json.dump(O, open(f"{where(model, 'results')}/front.json", "w"), indent=1)


if __name__ == "__main__": (main if sys.argv[1] == "write" else front)(sys.argv[2])
