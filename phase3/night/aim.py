"""N19: observer and controller in the channel. f^ = where the story stands, read from the clean memory (projection on the edit's vector, head by head); strength = gain (target - f^).
    python -m phase3.night.aim observer MODEL OUT ENTRY RUN      fits f^ on bank stories -> data/.../OUT_observer.pt and prints how well it foretells families left out"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def heads(D):
    """the value heads an entry uses: [(part, head)], D [parts, kinds, width]"""
    d = D.float().abs().sum(1).view(D.shape[0], -1, 128).sum(-1); return [tuple(map(int, x)) for x in torch.nonzero(d)]


def project(C, D):
    """C [stories, parts, kinds, width] clean entries (mean over each kind of token) -> [stories, heads]: mean over kinds of the projection on the unit vector of each head"""
    O = []
    for p, h in heads(D): v = D[p].float().mean(0)[h * 128:(h + 1) * 128]; O.append((C[:, p, :, h * 128:(h + 1) * 128].float() @ (v / v.norm()).to(C.device)).mean(1))
    return torch.stack(O, 1)


def observer(model, out, entry, run):
    F, R = f"{HERE}/data/phase3/{short(model)}/night/", f"{HERE}/results/phase3/{short(model)}/night/"; D = torch.load(F + out + "_directions.pt")[entry]["D"]; C = torch.load(F + out + "_contexts.pt"); G = np.load(R + run + "_read.npz")["none|"][:, :, 0]; y = np.nanmean(G, 1); k = np.array([r["k"] for r in json.load(open(F + run + ".json"))["rows"]]); X = project(C, D).numpy(); m, s = X.mean(0), X.std(0); Z = np.c_[np.ones(len(y)), (X - m) / s]; L = np.diag([0.] + [3.] * X.shape[1]); fit = lambda i: np.linalg.solve(Z[i].T @ Z[i] + L, Z[i].T @ y[i]); p = np.zeros(len(y))
    for i in range(6): te = k % 6 == i; p[te] = Z[te] @ fit(~te)
    w = fit(np.ones(len(y), bool)); O = dict(r=round(float(np.corrcoef(p, y)[0, 1]), 3), mean_error=round(float(abs(p - y).mean()), 3), error_of_the_mean=round(float(abs(y - y.mean()).mean()), 3), weights=w.round(3).tolist(), heads=[f"v{a // 2}.{b}" for a, b in heads(D)]); print(O); torch.save(dict(m=torch.tensor(m), s=torch.tensor(s), w=torch.tensor(w), entry=entry), F + out + "_observer.pt"); json.dump(O, open(R + out + "_observer.json", "w"), indent=1)


def level(b, P, W, D, o):
    """f^ for the stories of Prompts P"""
    w = W / W.sum(1, keepdim=True).clamp(min=1); K = P.record(); C = torch.stack([torch.einsum("ncr,ncd->nrd", w[:, :-1], K[p].float()) for p in b.parts], 1); X = (project(C, D) - o["m"].to(C.device)) / o["s"].to(C.device); return (o["w"][0].item() + X.double() @ o["w"][1:].to(C.device).double()).float()


def table(model, name):
    """distance of every story from the target, spread between stories, nats, facts"""
    from ..oracle import over_events
    R0 = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G, N = np.load(R0 + "_read.npz"), np.load(R0 + "_nats.npz"); R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; e = np.array([r["k"] for r in R]); m = {a: np.nanmean(G[a][:, :, 0], 1) for a in G.files}; seen = np.array([r["seen"] for r in R]); O = dict(read_before_writing=round(float(np.corrcoef(seen, m["none|"])[0, 1]), 3)); print("read before writing against the level written", O["read_before_writing"]); ci = lambda x: over_events(lambda i: np.nanmean(x[i]), e)
    for a in G.files:
        t = float(a.rstrip("|").split()[-1]) if a != "none|" else None; O[a] = dict(level=ci(m[a]), spread_between_stories=round(float(np.nanstd(m[a])), 2), nats=round(float(N[a].astype(float).sum(2).mean()), 2) if a in N.files else 0, fact_right=round(float((G[a][:, :, 2] == 0).mean()), 3), other=ci(np.nanmean(G[a][:, :, 1], 1) - np.nanmean(G["none|"][:, :, 1], 1)))
        if t is not None: O[a] |= dict(distance=ci(abs(m[a] - t)), unedited_distance=ci(abs(m["none|"] - t)))
        print(f"{a:28s}", O[a], flush=True)
    for a in G.files:
        if a.startswith("aim"): t = a.rstrip("|").split()[-1]; d = abs(m[a] - float(t)) - abs(m[f"the same for all, {t}|"] - float(t)); O[a]["distance_less_than_same_for_all"] = ci(-d); print(a, "nearer than the same for all by", O[a]["distance_less_than_same_for_all"])
    json.dump(O, open(R0 + "_aim.json", "w"), indent=1)


if __name__ == "__main__": dict(observer=observer, table=table)[sys.argv[1]](*sys.argv[2:])
