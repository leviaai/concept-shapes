"""Where will this text end, and where would it end with a push? (E7)
    python -m causal.forecast MODEL       -> results/causal/forecast_<model>.json, data/causal/forecast_<model>.pt

Rated answers of the calibration split (unsteered and pushed with one strength behind the gate; the strengths were given by design, not chosen by looking at the text). From the mean state of the first k tokens of the answer, read without any edit:
  reading        the benchmark's degree reader as it is (it was fitted on these sources too, so its error here flatters it)
  from state     state -> final rating                    from push     strength -> final rating (the curve's information)
  state + push   both, added                              state x push  the effect of the push may depend on the state
Kernel ridge, penalty chosen inside the training sources; five folds over sources. Then once on the development texts of `curve` and `curve+start`, whose sources and strengths are new"""
import json, os, sys
import torch
from behave.items import CONCEPTS
from behave.run import Bench, Linear, calibration, folder, rated, text_sha
from shapes.idea import run
from shapes.record import HERE

short = lambda m: m.split("/")[-1]; AT = (4, 8, 16, 32); KIND = ("from push", "from state", "state + push", "state x push"); LAMS = (.003, .01, .03, .1, .3, 1., 3.)


def kernel(kind, H, u, H2, u2):
    """H already centred and scaled to mean square length 1, u to mean square 1"""
    s, a = H @ H2.T, u[:, None] * u2[None] + .25 * (u[:, None] ** 2) * (u2[None] ** 2); return 1 + {"from push": a, "from state": s, "state + push": s + a, "state x push": s + a + s * u[:, None] * u2[None]}[kind]


class Forecast:
    def __init__(self, kind, H, u, y, lam): self.kind, self.m = kind, H.mean(0); self.s = (H - self.m).norm(dim=1).square().mean().sqrt(); self.us = u.square().mean().sqrt().clamp(min=1e-6); self.H, self.u = (H - self.m) / self.s, u / self.us; self.b = y.mean(); K = kernel(kind, self.H, self.u, self.H, self.u); self.a = torch.linalg.solve(K + lam * len(K) ** .5 * torch.eye(len(K), device=K.device, dtype=K.dtype), y - self.b)
    def __call__(self, H, u): return (kernel(self.kind, (H.double() - self.m) / self.s, u.double() / self.us, self.H, self.u) @ self.a + self.b).clamp(0, 9)
    def best(self, H, grid, target, rest=.01):
        """the strength of `grid` whose forecast is nearest to the target; among equals the weakest"""
        P = torch.stack([self(H, torch.full((len(H),), float(g), device=H.device)) for g in grid], 1); return torch.as_tensor(grid, device=H.device, dtype=torch.float32)[((P - target[:, None]).abs() + rest * torch.as_tensor(grid, device=H.device).abs()).argmin(1)]


def choose(kind, H, u, y, g):
    """penalty by leaving out groups of sources"""
    def err(lam): e = torch.zeros_like(y); [e.__setitem__(g == k, (Forecast(kind, H[g != k], u[g != k], y[g != k], lam)(H[g == k], u[g == k]) - y[g == k]).abs()) for k in g.unique()]; return float(e.mean())
    return min(LAMS, key=err)


def states(b, c, l, rows, texts, src):
    """-> {k: [n, width]}: mean state of the first k tokens (or of all, if there are fewer)"""
    X = []
    for r, t in zip(rows, texts): h = b.ids(b.body(src[r["id"]])); e = b.lab.enc(t); X.append((h + e, len(h), len(h) + len(e)))
    with torch.inference_mode(): _, tok = run(b.lab, X, grab=[l], tokens=True)
    return {k: torch.stack([t[0][:k].cuda().float().mean(0) for t in tok]).double() for k in AT}


def main(model):
    b = Bench(model); src = {d["id"]: d for d in b.items}; O, keep = dict(model=model, split="calibration, five folds over sources; `development`: new sources"), {}; has = os.path.exists(f"{folder(model, 'results')}/develop.jsonl"); text = {text_sha(t): t for s in ("calibrate", "stretch", *(("develop",) if has else ())) for l in open(f"{folder(model)}/{s}.jsonl") for t in [json.loads(l)["text"]]}
    for c in CONCEPTS:
        q = b.set[c]; l = q["layer"]; R = [r for r in calibration(model, c, q) if text[r["text_sha"]]]; f = lambda y: 4.5 if y < 0 else float(y); y = torch.tensor([f(r["y"]) for r in R], device=0).double(); u = torch.tensor([float(r["u"]) for r in R], device=0).double(); ids = sorted({r["id"] for r in R}); g = torch.tensor([ids.index(r["id"]) % 5 for r in R], device=0); H = states(b, c, l, R, [text[r["text_sha"]] for r in R], src); read = Linear(**b.parts[c][l]["reader2"], clip=True); O[c] = dict(n=len(R), at={}); D = None
        if has:
            D = [r for r in rated(model, "develop") if r["concept"] == c and r["method"] in ("curve", "curve+start") and r["y"] is not None and text[r["text_sha"]]]; full = {(j["id"], j["method"], j["target"]): j for j in map(json.loads, open(f"{folder(model)}/develop.jsonl"))}; ud = torch.tensor([full[r["id"], r["method"], r["target"]]["ctl"]["u0"] for r in D], device=0).double(); yd = torch.tensor([f(r["y"]) for r in D], device=0).double(); Hd = states(b, c, l, D, [text[r["text_sha"]] for r in D], src)
        for k in AT:
            e = {"reading": float((read(H[k]) - y).abs().mean())}; d = {}
            for kind in KIND:
                p = torch.zeros_like(y); [p.__setitem__(g == v, Forecast(kind, H[k][g != v], u[g != v], y[g != v], choose(kind, H[k][g != v], u[g != v], y[g != v], g[g != v]))(H[k][g == v], u[g == v])) for v in range(5)]; e[kind] = float((p - y).abs().mean())
                if D: d[kind] = float((Forecast(kind, H[k], u, y, choose(kind, H[k], u, y, g))(Hd[k], ud) - yd).abs().mean())
            if D: d["reading"] = float((read(Hd[k]) - yd).abs().mean())
            O[c]["at"][k] = dict(calibration=e, development=d); print(f"{c:12s} after {k:2d} tokens  " + "  ".join(f"{n} {v:.2f}" + (f"/{d[n]:.2f}" if d else "") for n, v in e.items()), flush=True)
        P = torch.cat([H[k] for k in AT]); n = len(AT); lam = choose("state x push", P, u.repeat(n), y.repeat(n), g.repeat(n)); F = Forecast("state x push", P, u.repeat(n), y.repeat(n), lam); keep[c] = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in vars(F).items()}
    os.makedirs(f"{HERE}/data/causal", exist_ok=True); torch.save(keep, f"{HERE}/data/causal/forecast_{short(model)}.pt"); os.makedirs(f"{HERE}/results/causal", exist_ok=True); json.dump(O, open(f"{HERE}/results/causal/forecast_{short(model)}.json", "w"), indent=1)


def load(model, c):
    F = Forecast.__new__(Forecast); [setattr(F, k, v.cuda() if torch.is_tensor(v) else v) for k, v in torch.load(f"{HERE}/data/causal/forecast_{short(model)}.pt")[c].items()]; return F


if __name__ == "__main__": main(sys.argv[1])
