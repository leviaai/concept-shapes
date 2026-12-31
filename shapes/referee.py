"""Did an edit learn the shape or a table? Two referees that never see the edit say where an edited state landed.
    python -m shapes.referee MODEL    -> results/referee_<model>.json

  J++     the word whose lens direction the state points to most, scores standardised over untouched states (lens.py; its clusters are weighted on sentences for fitting, no steps)
  nearest the closest centroid of the untouched states of OTHER sentences (the usual check; a table looks good to it by construction)
Edits are fitted on the even sentences and refereed on the odd ones. `seen`: the step was among the examples. `unseen`: both of its values were left out.
For each: share that landed on the value one step on (right), stayed (still), on the wrong side or elsewhere (lost); and `off`: distance to the nearest centroid, relative to what untouched states have (1 = as natural as a real state).
`half`: half of the edit, h + (f(h) - h) / 2. On a line or a ring that ends between the two values and is as natural as they are; between two entries of a table there is nothing, and `off` shows how empty."""
import argparse, json, os
import torch
from .fields import fit
from .follow import along
from .lens import vectors
from .record import HERE
from .steer import TASK, Bench, Lab


def go(lab, name):
    B = Bench(lab, name, n_fit=30, n_val=1, n_test=1); c, H, src, nxt = B.c, B.H, B.src, B.nxt; J = vectors(lab, B.words, H[::2], B.layers, ("J++",))["J++"]; out = {}
    for l in B.layers:
        h = H[:, :, l].float().cuda(); tr, te = h[::2], h[1::2]; W = J[l]; mu, sd = (tr.flatten(0, 1) @ W.T).mean(0), (tr.flatten(0, 1) @ W.T).std(0); C = tr.mean(0); lens = lambda x: ((x @ W.T - mu) / sd).argmax(-1); near = lambda x: torch.cdist(x, C)
        y = torch.arange(B.V, device=0).repeat(len(te), 1); base = near(te.flatten(0, 1)).gather(1, y.flatten()[:, None]).mean(); r = dict(own={"J++": round((lens(te) == y).float().mean().item(), 3), "nearest": round((near(te.flatten(0, 1)).argmin(1) == y.flatten()).float().mean().item(), 3)})

        def make(kind, values):
            s = [v for v in src if v in values and nxt(v) in values]
            if kind == "along": return along(c, tr, values, B.step, 3 if c.cyclic else 2, 1)
            f = fit(tr[:, s].flatten(0, 1), tr[:, [nxt(v) for v in s]].flatten(0, 1), kind, 1 if kind == "mean" else 11); return lambda x, v=None: f(x)
        for kind in ("mean", "affine", "ridge", "along"):
            full = make(kind, list(range(B.V)))
            for what in ("seen", "unseen"):
                X, T, F = [], [], []
                for o in src: f = full if what == "seen" else make(kind, [v for v in range(B.V) if v not in (o, nxt(o))]); x = te[:, o]; X.append(f(x, None)); F.append(x); T += [(o, nxt(o))] * len(x)
                X, F = torch.cat(X), torch.cat(F); t = torch.tensor(T, device=0); q = {}
                for who, at in (("J++", lens(X)), ("nearest", near(X).argmin(1))): q[who] = dict(right=round((at == t[:, 1]).float().mean().item(), 3), still=round((at == t[:, 0]).float().mean().item(), 3)); q[who]["lost"] = round(1 - q[who]["right"] - q[who]["still"], 3)
                q["off"] = round((near(X).min(1)[0].mean() / base).item(), 2); q["off_half"] = round((near((X + F) / 2).min(1)[0].mean() / base).item(), 2); r[f"{kind} {what}"] = q
        out[str(l)] = r; print(f"{name:12s} L{l:<2d} untouched: J++ {r['own']['J++']:.2f} nearest {r['own']['nearest']:.2f} | J++ says right/still: " + " | ".join(f"{k} {r[k]['J++']['right']:.2f}/{r[k]['J++']['still']:.2f} (nearest {r[k]['nearest']['right']:.2f}, off {r[k]['off']:.1f})" for k in r if k != "own"), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); f = f"{HERE}/results/referee_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}; print(a.model)
    for n in a.concepts.split(","): O[n] = go(lab, n); json.dump(O, open(f, "w"), indent=1)
