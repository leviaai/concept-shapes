"""What do the features of a sparse autoencoder make of a shape, and can they propose candidates? Mistral 5 Nano, SAEs of Levia-AI/mistral-5-nano-saes in data/sae.
    python -m shapes.sae            -> results/sae_nano.json     (CPU)
Known concepts: features that tell the values apart (F over sentences, the threshold from the same test with the values shuffled inside each sentence), and how each is tuned over the values:
  dial   follows the order up or down (|rank correlation| > .8)       -> one vector should do
  bump   active on neighbours only, silent at both sides or ends      -> the concept is tiled: a curve, probe it with an affine edit
  other  neither
Unknown order: `order()` asks whether the values can be put on a line or ring by their features alone; compared with the true order."""
import json, os
import numpy as np
import torch
from safetensors.torch import load_file
from .concepts import ALL
from .record import DATA, HERE


class SAE:
    def __init__(s, block):
        d = f"{DATA}/sae/block{block}_32k"; s.cfg = json.load(open(d + "/cfg.json")); [setattr(s, k, v.float()) for k, v in load_file(d + "/sae.safetensors").items()]; s.dir = d

    def encode(s, x): f = ((x - s.mean) * s.scale - s.b_dec) @ s.W_enc.T + s.b_enc; return torch.where(f > s.threshold, f, torch.zeros_like(f))
    def decode(s, f): return (f @ s.W_dec + s.b_dec) / s.scale + s.mean

    def words(s):
        import gzip
        return {r["feature"]: r["pushes"][:5] for r in map(json.loads, gzip.open(s.dir + "/features.jsonl.gz", "rt"))}


def fstat(F):
    """F [sentences, values, features] -> between values against the rest, the sentence taken off"""
    F = F - F.mean(1, keepdim=True); m = F.mean(0); T, V, _ = F.shape; return T * m.pow(2).sum(0) / (V - 1) / ((F - m).pow(2).sum((0, 1)) / ((T - 1) * (V - 1))).clamp(min=1e-6)


def tuning(m, cyclic):
    """m [values]: mean activity"""
    from scipy.stats import spearmanr
    on = m > .5 * m.max(); n = len(m); k = int(on.sum())
    if cyclic: runs = int((on & ~np.roll(on, 1)).sum()); return "bump" if runs == 1 and 2 <= k <= n / 2 + 1 else "single" if k == 1 else "other"
    r = abs(spearmanr(m, np.arange(n))[0])
    if r > .8: return "dial"
    runs = int(on[0]) + int((on[1:] & ~on[:-1]).sum()); return "single" if k == 1 else "bump" if runs == 1 and k <= n / 2 + 1 else "other"


def main():
    Z = np.load(f"{DATA}/Mistral-5-Nano.npz"); L = [round(d * 40) - 1 for d in Z["layers"].tolist()]; O = {}; rng = np.random.default_rng(0)
    for b in (20, 22, 26, 30, 32):
        s = SAE(b); W = s.words(); i = L.index(b); X = {c.name: torch.from_numpy(Z[c.name][:, :, 0, i].astype(np.float32)) for c in ALL}; A = torch.cat([x.flatten(0, 1) for x in X.values()]); R = s.decode(s.encode(A)); ev = 1 - ((A - R) ** 2).sum() / ((A - A.mean(0)) ** 2).sum()
        O[b] = dict(explained=round(ev.item(), 3), concepts={}); print(f"block {b}: explained variance on our words {ev:.3f} (its own test: {s.cfg['explained_variance']:.3f})")
        for c in ALL:
            F = s.encode(X[c.name]); f = fstat(F); G = torch.stack([t[torch.from_numpy(rng.permutation(len(c.values)))] for t in F]); cut = max(fstat(G).max().item(), 5.); ids = torch.nonzero(f > cut)[:, 0].tolist(); M = F.mean(0).numpy(); kind = {j: tuning(M[:, j], c.cyclic) for j in ids}; n = {k: sum(v == k for v in kind.values()) for k in ("dial", "bump", "single", "other")}
            on = {j: M[:, j] for j in ids}; perms = [rng.permutation(len(c.values)) for _ in range(200)]; null = {k: np.array([sum(tuning(m[q], c.cyclic) == k for m in on.values()) for q in perms]) for k in ("dial", "bump")}; chance = {k: dict(chance=round(float(v.mean()), 1), p=round(float((1 + (v >= n[k]).sum()) / 201), 3)) for k, v in null.items()}
            x = X[c.name]; d = (x - x.mean(1, keepdim=True)).mean(0); r = s.decode(F); r = (r - r.mean(1, keepdim=True)).mean(0); kept = 1 - ((d - r) ** 2).sum() / (d ** 2).sum()                    # how much of the differences between values the SAE rebuilds
            best = sorted(ids, key=lambda j: -M[:, j].max())
            O[b]["concepts"][c.name] = dict(features=len(ids), cut=round(cut, 1), **n, by_chance=chance, values_rebuilt=round(kept.item(), 3), examples=[dict(feature=j, tuned=kind[j], on=[c.values[v] for v in np.flatnonzero(M[:, j] > .5 * M[:, j].max())], pushes=W.get(j)) for k in ("dial", "bump", "single") for j in [q for q in best if kind[q] == k][:4]])
            print(f"  {c.name:18s} {len(ids):3d} features: " + " ".join(f"{k} {v:2d}" + (f" (chance {chance[k]['chance']:4.1f}, p {chance[k]['p']:.3f})" if k in chance else "") for k, v in n.items()) + f" | differences rebuilt {kept:.2f}")
    json.dump(O, open(f"{HERE}/results/sae_nano.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__": main()
