"""What the gradients of unedited texts foretell for an edit of the wish: movement of the feeling for a root of two nats, in stories where the event happens and where it does not. late reading only (the stored gradients): what the writer draws from the edited words itself, not what the later words of the prompt draw from them.
    python -m phase3.night.wishlaw MODEL SCORES"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def foretold(g, f, story, fam, well):
    """g: <gradient, edit> for each text -> movement per root(2 nats) = cov inside stories / sd inside stories; for both events; families resampled"""
    u = np.unique(story); ix = [np.flatnonzero((story == i) & ~np.isnan(f)) for i in u]; ix = [x for x in ix if len(x) > 2]; C = np.array([((f[x] - f[x].mean()) * (g[x] - g[x].mean())).sum() for x in ix]); V = np.array([((g[x] - g[x].mean()) ** 2).sum() for x in ix]); n = np.array([len(x) - 1 for x in ix]); w = np.array([well[x[0]] for x in ix]); k = np.array([fam[x[0]] for x in ix]); sd = np.sqrt(V.sum() / n.sum())
    def val(j): a = [C[j][w[j] == q].sum() / max(n[j][w[j] == q].sum(), 1) / sd for q in (1, 0)]; return a[0], a[1], (a[0] - a[1]) / 2, (a[0] + a[1]) / 2
    r = np.random.default_rng(0); F = np.unique(k); at = {q: np.flatnonzero(k == q) for q in F}; B = np.array([val(np.concatenate([at[q] for q in r.choice(F, len(F))])) for _ in range(1000)]); m = val(np.arange(len(ix))); return {nm: [round(float(m[i]), 3), *np.round(np.percentile(B[:, i], [2.5, 97.5]), 3).tolist()] for i, nm in enumerate(("happens", "does_not", "turns", "does_not_turn"))}


def main(model, src):
    from .preference import KINDS
    F = f"{HERE}/data/phase3/{short(model)}/night/"; T = torch.load(F + f"{src}_scores.pt", mmap=True); J = T["jobs"]; use = [i for i, j in enumerate(J) if j["arm"] == "none|"]; ro = [T["roles"].index(q) for q in KINDS]; R = T["rows"]; f = np.array([J[i]["f"][0] for i in use]); st = np.array([J[i]["i"] for i in use]); fam = np.array([R[i]["k"] for i in st]); well = np.array([R[i]["well"] for i in st])
    S = torch.stack([T["S"][i][ro].float() for i in use]); E = {n: e["D"].float() for n, e in torch.load(F + "wish_directions.pt").items()}; c = torch.load(F + f"{src}_directions.pt")["channel, mean"]["D"].float(); z = torch.zeros(c.shape[0], len(KINDS), c.shape[2]); z[:, 2:] = c; E["(feeling behind: channel, mean)"] = z; O = {}
    for n, D in E.items(): g = torch.einsum("nkpd,pkd->n", S, D).numpy(); O[n] = foretold(g, f, st, fam, well); print(f"{n:38s}", O[n], flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/wishlaw.json", "w"), indent=1); return S, f, st, fam, well


if __name__ == "__main__": main(*sys.argv[1:])
