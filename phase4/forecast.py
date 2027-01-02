"""Level 0: do slopes of unedited texts foretell what an edit does to FACTS? For every fixed edit of the night with texts on disk: foretold (slope along the edit x strength, over the unedited bank texts) against found.
    python -m phase4.forecast MODEL"""
import json, os, sys
import numpy as np, torch
from scipy.stats import spearmanr
from shapes.record import HERE
from phase2.emotion import short
from .signed import load


def main(model):
    torch.set_num_threads(16); S, Y, well, k, st = load(model); D0 = f"{HERE}/data/phase3/{short(model)}/night/"; E = torch.load(D0 + "n3_directions.pt"); C = json.load(open(D0 + "prices.json")); import hashlib; T = []
    def strength(e, t): key = hashlib.sha1(e["D"].float().numpy().tobytes()).hexdigest()[:16] + f"|None|late|None|{t}"; return C.get(key)
    for run in ("n4", "n20", "n22", "n24", "fin1", "fin2", "fin3", "n10_again", "finp", "n33", "fin33"):
        p = f"{HERE}/results/phase3/{short(model)}/night/{run}_read.npz"
        if not os.path.exists(p): continue
        G = np.load(p); R = json.load(open(D0 + run + ".json"))["rows"]; w = np.array([bool(r["well"]) for r in R]); told = lambda g: np.where(g[:, :, 2] == 2, 0., np.where((g[:, :, 2] == 0) == w[:, None], 1., -1.)).mean(1); z = (G["none|"][:, :, 2] == 0).mean(1)
        for a in dict.fromkeys(c[:-2] for c in G.files if c.endswith("|+")):
            n, _, t = a.rpartition(" @")
            if n not in E or "D" not in E[n] or not t.replace(".", "").isdigit() or E[n]["D"].shape[0] != 56: continue
            x = strength(E[n], float(t))
            if x is None or float(E[n]["D"][1::2].abs().sum()) == 0: continue          # values only
            p_, m_ = G[a + "|+"], G[a + "|-"]; D = E[n]["D"].float()[1::2]; q = x * (torch.einsum("nlw,lw->n", S[:, 0], D[:, 0]) + torch.einsum("nlw,lw->n", S[:, 1], D[:, 1:].mean(1) if D.shape[1] > 1 else D[:, 0])).numpy(); r = lambda g: (g[:, :, 2] == 0).mean(1) - z; c = np.where(w, r(m_), r(p_)).mean(); f = np.where(w, r(p_), r(m_)).mean(); s = np.nanmean(np.nanmean(p_[:, :, 0], 1) - np.nanmean(m_[:, :, 0], 1))
            T.append(dict(run=run, arm=a, prose=run in ("n10_again", "finp"), swing=s, told=float((told(p_) - told(m_)).mean()), clash=100 * c, fits=100 * f, foretold_swing=2 * float((q * Y["feeling"]).mean()), foretold_told=2 * float((q * Y["told_good"]).mean()), foretold_clash=-100 * float((q * Y["right"] * np.where(well == 1, 1, -1)).mean()), foretold_nats=.5 * float((q ** 2).mean())))
    for lab, L in (("frame stories", [t for t in T if not t["prose"]]), ("prose", [t for t in T if t["prose"]])):
        v = lambda n: np.array([t[n] for t in L]); print(f"{lab}: {len(L)} edits; rank agreement (Spearman) foretold and found: swing {spearmanr(v('foretold_swing'), v('swing'))[0]:.2f}, told event {spearmanr(v('foretold_told'), v('told'))[0]:.2f}, facts in the clash {spearmanr(v('foretold_clash'), v('clash'))[0]:.2f}; beyond strength (clash per swing): {spearmanr(v('foretold_told') / v('foretold_swing'), v('clash') / v('swing'))[0]:.2f}; simply nats -> clash {spearmanr(-v('foretold_nats'), v('clash'))[0]:.2f}; found swing -> found clash {spearmanr(v('swing'), -v('clash'))[0]:.2f}")
    [print({a: (round(b, 2) if isinstance(b, float) else b) for a, b in t.items()}) for t in sorted(T, key=lambda t: t["clash"] / t["swing"])[:4] + sorted(T, key=lambda t: t["clash"] / t["swing"])[-4:]]; json.dump(T, open(f"{HERE}/results/phase4/{short(model)}/forecast.json", "w"), indent=1, default=float)


if __name__ == "__main__": main(*sys.argv[1:])
