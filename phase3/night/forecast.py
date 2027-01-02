"""What more texts would bring. If f = <s, d> + rest with the part h2 from herit.py, the ridge forecast at N texts has an expected correlation that follows from the kernel alone. Compared with the learning curve that was measured; beyond the texts there are, by drawing slopes from the fitted spectrum.
    python -m phase3.night.forecast MODEL OUT"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short


def expected(K, tr, te, h2):
    """K with mean diagonal 1 -> correlation between forecast and f that is expected when d is drawn at random"""
    A = h2 * K[np.ix_(tr, tr)] + (1 - h2) * np.eye(len(tr)); B = h2 * K[np.ix_(te, tr)]; e = (B * np.linalg.solve(A, B.T).T).sum(1).mean(); return float(np.sqrt(e))


def measured(K, f, tr, te, h2): return K[np.ix_(te, tr)] @ np.linalg.solve(K[np.ix_(tr, tr)] + (1 - h2) / h2 * np.eye(len(tr)), f[tr])


def main(model, out):
    from .directions import natural
    from .geom import centred, load
    from .score import SPAN
    torch.set_num_threads(24); R = f"{HERE}/results/phase3/{short(model)}/night/"; H = json.load(open(R + "n3_herit.json")); Z = load(model, out); Z["S"] = Z["S"][:, [Z["roles"].index(r) for r in SPAN]]; _, _, sc = natural(model, "n3"); _, st, k, f, S, _ = centred(Z); k, f, st = k.numpy(), f.double().numpy(), st.numpy(); x = S * sc[:, 0][None, None]; del S; O = {}; fam = np.unique(k); g = np.random.default_rng(0); fo = {int(v): i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[int(v)] for v in k])
    for name, X in (("values", x[:, :, 1::2].reshape(len(x), -1)), ("channel", torch.stack([x[:, :, 2 * l + 1, h * 128:(h + 1) * 128] for l, h in ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3))], 2).reshape(len(x), -1))):
        h2 = H[name]["all three"]["part"][0]; K = (X @ X.T).double().numpy(); K /= K.diagonal().mean(); o = {}; ev = np.linalg.eigvalsh(K[:3000, :3000])[::-1].clip(0) / min(len(K), 3000)
        for part in (.0625, .125, .25, .5, 1.):
            P = np.zeros(len(f)); E = []
            for i in range(6):
                te, tr = np.nonzero(fold == i)[0], np.nonzero(fold != i)[0]; v = np.unique(k[tr]); tr = g.permutation(tr)[:int(part * len(tr))]; P[te] = measured(K, f, tr, te, h2); E.append(expected(K, tr, te[:400], h2))
            o[len(tr)] = dict(measured=round(float(np.corrcoef(P, f)[0, 1]), 3), expected=round(float(np.mean(E)), 3)); print(name, len(tr), o[len(tr)], flush=True)
        m = np.arange(1, len(ev) + 1); a, b = np.polyfit(np.log(m[30:800]), np.log(ev[30:800]), 1); tail = np.exp(b + a * np.log(np.arange(1, 60001))); lam = np.r_[ev[:300], tail[300:]]; lam = lam / lam.sum(); print(name, "h2", h2, "spectrum falls as rank to the", round(a, 2))
        for N in (2400, 5000, 7700, 12800, 25600, 100000):                # fixed point for ridge with random design: learned part of every direction
            s2 = (1 - h2) / h2; t = s2
            for _ in range(200): t = s2 + (lam * t / (t + N * lam) * 1.).sum()
            o[f"forecast {N}"] = round(float(np.sqrt(h2 * (lam * N * lam / (t + N * lam)).sum())), 3)
        print(name, {q: v for q, v in o.items() if "forecast" in str(q)}, flush=True); O[name] = o
    json.dump(O, open(R + out + "_forecast.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
