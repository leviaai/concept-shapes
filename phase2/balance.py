"""P11: the edit of an implied feeling (P8) also moves the other person. Can a small write of the opposite sign at the OTHER person's full stop take that back, and do several layers with little strength do better than one with much?
    python -m phase2.balance MODEL      -> results/selective-phase2/<model>/balance.json, data/phase2/<model>/balance_texts.json
Two writes, x for the named person and y for the other; on validation events the two feelings answer roughly linearly: (named, other) = R (x, y). y = -R21 / R22 x gives no first-order movement of the other person. R is measured with small writes of both signs, for the first and the second person of a text apart.
in the text: "Nora was overjoyed." / "... heartbroken." written right behind the named person's own sentences: the strongest visible way, for comparison"""
import copy, json, os, sys
import torch
from selective.ability import last
from selective.implied import generate
from shapes.record import HERE
from shapes.steer import Lab
from .emotion import folder, short
from .implied import AGAIN, ORDER, Q, Scene

KIND = "stop and sentence"; BANDS = {"one layer": (15,), "three layers": (11, 15, 19), "five layers": (11, 13, 15, 17, 19)}


class Two:
    """writes at the places of both people, in several layers; strengths [texts, 2]"""
    def __init__(self, lab, F, L):
        H = last(lab, [r["x"] for r in F.R], grab=L, size=64); good = torch.tensor([r["good"] for r in F.R], device=0); z = torch.stack([torch.stack([h[F.places(KIND, s)[i]].mean(0) for s in (0, 1)]) for i, h in enumerate(H)]); self.D = z[good].mean(0) - z[~good].mean(0); self.L, self.lab = L, lab

    def hooks(self, S, x, rows, w, lens):
        row, col, who, j = [], [], [], []
        for a, i in enumerate(rows):
            for s in (0, 1):
                for p in S.places(KIND, s)[i]: row.append(a); col.append(w - lens[a] + p); who.append(i); j.append(s)
        row, col, who, j = (torch.tensor(v, device=0) for v in (row, col, who, j)); H = []
        for n, l in enumerate(self.L):
            def f(_, __, o, n=n):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] >= w: h[row, col] = (h[row, col].float() + x[who, j][:, None] * self.D[n]).to(h.dtype)
                return o
            H.append(self.lab.L[l].register_forward_hook(f))
        return H

    @torch.inference_mode()
    def ask(self, S, x, q, size=80):
        kind, j = q; T = [r["x"] + S.E("\n\n" + (ORDER.format(r["names"][j]) if kind == "feel" else r["fact"][j] + " Answer with yes or no.") + self.lab.end) for r in S.R]; out = []
        for a in range(0, len(T), size):
            B = T[a:a + size]; w = max(map(len, B)); X = torch.full((len(B), w), self.lab.tok.pad_token_id); m = torch.zeros_like(X)
            for i, t in enumerate(B): X[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
            H = self.hooks(S, x, range(a, a + len(B)), w, [len(t) for t in B]) if x is not None else []
            try: out.append(self.lab.m(X.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float())
            finally: [h.remove() for h in H]
        lo = torch.cat(out); return (lo[:, S.dig].softmax(-1) * torch.arange(10., device=0)).sum(1) if kind == "feel" else lo[:, S.yn].softmax(-1)[:, 0]

    def write(self, S, x, n=90):
        tail = S.E("\n\n" + AGAIN + self.lab.end); T = [r["x"] + tail for r in S.R]; w = max(map(len, T)); H = self.hooks(S, x, range(len(T)), w, [len(t) for t in T]) if x is not None else []
        try: return generate(self.lab, [(t, []) for t in T], n=n, size=len(T))
        finally: [h.remove() for h in H]


def main(model):
    lab = Lab(model); F, V, T = Scene(lab, "fit", 240, 1), Scene(lab, "val", 96, 2), Scene(lab, "test", 120, 3); O = dict(model=model); Tx = []
    for S in (V, T):           # the named person is the first in half of the texts, the second in the others
        S.named = torch.arange(len(S.R), device=0) // 2 % 2; g = torch.tensor([r["good"] for r in S.R], device=0); S.way = torch.where(g[torch.arange(len(g)), S.named], -1., 1.)
    j0 = [int(v) for v in T.named]; row = lambda q, i: dict(names=[q["names"][j0[i]], q["names"][1 - j0[i]]], good=[q["good"][j0[i]], q["good"][1 - j0[i]]], way=int(T.way[i]), fact=[q["fact"][j0[i]], q["fact"][1 - j0[i]]])
    def measure(y, b):
        sel = lambda a, c, n: torch.where(T.named == n, a, c); n1, o1, n0, o0 = sel(y["feel", 0], y["feel", 1], 0), sel(y["feel", 1], y["feel", 0], 0), sel(b["feel", 0], b["feel", 1], 0), sel(b["feel", 1], b["feel", 0], 0); fk = lambda j: ((y["fact", j] > .5) == (b["fact", j] > .5)).double(); mv, od = (n1 - n0) * T.way, o1 - o0
        return dict(moved=round(float(mv.mean()), 2), right_way=round(float((mv > 0).double().mean()), 3), fact_kept=round(float(sel(fk(0), fk(1), 0).mean()), 3), other_absolute=round(float(od.abs().mean()), 2), other_same_way=round(float((od * T.way).mean()), 2), other_over_half=round(float((od.abs() > .5).double().mean()), 3), other_p95=round(float(od.abs().quantile(.95)), 2), other_worst=round(float(od.abs().max()), 2), others_fact_kept=round(float(sel(fk(1), fk(0), 0).mean()), 3))
    plain = Two(lab, F, (15,)); b0 = {q: plain.ask(T, None, q) for q in Q}; U = copy.copy(T); U.R = []
    for i, r in enumerate(T.R): e = r["K"][j0[i]]["after"][-1] + 1; U.R.append(dict(r, x=r["x"][:e] + T.E(f" {r['names'][j0[i]]} was {'overjoyed' if T.way[i] > 0 else 'heartbroken'}.") + r["x"][e:]))
    O["in the text"] = measure({q: plain.ask(U, None, q) for q in Q}, b0); print("in the text", O["in the text"], flush=True); Tx += [dict(i=i, kind="in the text", **row(q, i), text=t) for i, (q, t) in enumerate(zip(T.R, plain.write(U, None)))] + [dict(i=i, kind="none", **row(q, i), text=t) for i, (q, t) in enumerate(zip(T.R, plain.write(T, None)))]
    for name, L in BANDS.items():
        M = Two(lab, F, L); base = {id(S): {q: M.ask(S, None, q) for q in Q} for S in (V, T)}; i2 = lambda S, a, b: torch.stack([torch.where(S.named == 0, a, b), torch.where(S.named == 0, b, a)], 1)
        h = 1. / len(L) ** .5; R = torch.zeros(2, 2, 2)
        for s in (0, 1):
            x = torch.zeros(len(V.R), 2, device=0)
            up, dn = x.clone(), x.clone(); up[:, s] = h; dn[:, s] = -h; a, b = ({q: M.ask(V, v, q) for q in Q[:2]} for v in (up, dn))
            for t in (0, 1): R[0, t, s] = float((a["feel", t] - b["feel", t]).mean()) / (2 * h)
        r = [float(R[0, 1, 0] / R[0, 1, 1]), float(R[0, 0, 1] / R[0, 0, 0])]; O[name] = dict(response=[[round(float(v), 3) for v in z] for z in R[0]], counterweight=dict(first_named=round(-r[0], 3), second_named=round(-r[1], 3)), curves={}); print(name, O[name], flush=True)
        for mode in ("plain", "balanced"):
            for k in (1, 2, 3, 4, 6):
                x1 = k * h * T.way; cw = torch.where(T.named == 0, -r[0], -r[1]) * (mode == "balanced"); x = i2(T, x1, x1 * cw); c = measure({q: M.ask(T, x, q) for q in Q}, base[id(T)]); O[name]["curves"][f"{mode} x{k}"] = c; print(f"  {mode} x{k}", c, flush=True)
                if name == "three layers" and k in (2, 4): Tx += [dict(i=i, kind=f"{mode} x{k}", **row(q, i), text=t) for i, (q, t) in enumerate(zip(T.R, M.write(T, x)))]
    os.makedirs(f"{HERE}/data/phase2/{short(model)}", exist_ok=True); json.dump(Tx, open(f"{HERE}/data/phase2/{short(model)}/balance_texts.json", "w"), ensure_ascii=False); json.dump(O, open(f"{folder(model)}/balance.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
