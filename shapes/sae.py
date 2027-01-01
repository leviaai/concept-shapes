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


def tuning(M, cyclic):
    """M [..., values]: mean activity -> dial, bump, single or other, for all of them at once"""
    from scipy.stats import rankdata
    M = np.asarray(M); on = M > .5 * M.max(-1, keepdims=True); n = M.shape[-1]; k = on.sum(-1)
    if cyclic: runs = (on & ~np.roll(on, 1, -1)).sum(-1); return np.where((runs == 1) & (k >= 2) & (k <= n / 2 + 1), "bump", np.where(k == 1, "single", "other"))
    r = rankdata(M, axis=-1); r = r - r.mean(-1, keepdims=True); t = np.arange(n) - (n - 1) / 2; rho = np.abs(r @ t) / np.sqrt(np.maximum((r ** 2).sum(-1) * (t @ t), 1e-12)); runs = on[..., 0] + (on[..., 1:] & ~on[..., :-1]).sum(-1)
    return np.where(rho > .8, "dial", np.where(k == 1, "single", np.where((runs == 1) & (k <= n / 2 + 1), "bump", "other")))


def one(b):
    """one block: activities are means over all recordings of the same sentences (record.py nano --seed N), so that no single set of neighbours decides; explained variance and rebuilding are for single states"""
    torch.set_num_threads(6); Zs = [np.load(f) for f in files()]; i = [round(d * 40) - 1 for d in Zs[0]["layers"].tolist()].index(b); rng = np.random.default_rng(b); s = SAE(b); W = s.words(); X = {c.name: torch.stack([torch.from_numpy(Z[c.name][:, :, 0, i].astype(np.float32)) for Z in Zs]) for c in ALL}; A = torch.cat([x.flatten(0, 2) for x in X.values()]); m = A.mean(0); e = sum(float(((a - s.decode(s.encode(a))) ** 2).sum()) for a in A.split(4096)); ev = 1 - e / float(((A - m) ** 2).sum()); O = dict(explained=round(ev, 3), recordings=len(Zs), concepts={}); out = [f"block {b}: explained variance on our words {ev:.3f} (its own test: {s.cfg['explained_variance']:.3f})"]
    for c in ALL:
        E = torch.stack([s.encode(x) for x in X[c.name]]); F = E.mean(0); f = fstat(F); G = torch.stack([t[torch.from_numpy(rng.permutation(len(c.values)))] for t in F]); cut = max(fstat(G).max().item(), 5.); ids = torch.nonzero(f > cut)[:, 0].tolist(); M = F.mean(0).numpy(); kind = dict(zip(ids, tuning(M[:, ids].T, c.cyclic).tolist())); n = {k: sum(v == k for v in kind.values()) for k in ("dial", "bump", "single", "other")}
        T = tuning(np.stack([M[q][:, ids].T for q in [rng.permutation(len(c.values)) for _ in range(1000)]]), c.cyclic) if ids else np.zeros((1000, 0), str); null = {k: (T == k).sum(1) for k in ("dial", "bump")}; chance = {k: dict(chance=round(float(v.mean()), 1), p=round(float((1 + (v >= n[k]).sum()) / 1001), 4)) for k, v in null.items()}
        x = X[c.name]; d = (x - x.mean(2, keepdim=True)).mean((0, 1)); r = torch.stack([s.decode(q) for q in E]); r = (r - r.mean(2, keepdim=True)).mean((0, 1)); kept = 1 - ((d - r) ** 2).sum() / (d ** 2).sum()                    # how much of the differences between values the SAE rebuilds
        best = sorted(ids, key=lambda j: -M[:, j].max())
        O["concepts"][c.name] = dict(features=len(ids), cut=round(cut, 1), **n, by_chance=chance, values_rebuilt=round(kept.item(), 3), examples=[dict(feature=j, tuned=kind[j], on=[c.values[v] for v in np.flatnonzero(M[:, j] > .5 * M[:, j].max())], pushes=W.get(j)) for k in ("dial", "bump", "single") for j in [q for q in best if kind[q] == k][:4]])
        out.append(f"  {c.name:18s} {len(ids):3d} features: " + " ".join(f"{k} {v:2d}" + (f" (chance {chance[k]['chance']:4.1f}, p {chance[k]['p']:.3f})" if k in chance else "") for k, v in n.items()) + f" | differences rebuilt {kept:.2f}")
    return b, O, "\n".join(out)


def files(): import glob; return [f"{DATA}/Mistral-5-Nano.npz"] + sorted(glob.glob(f"{DATA}/Mistral-5-Nano-s[0-9]*.npz"))


def main():
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    O = {}
    with ProcessPoolExecutor(5, mp_context=mp.get_context("spawn")) as e:
        for b, o, t in e.map(one, (20, 22, 26, 30, 32)): O[b] = o; print(t, flush=True)
    json.dump(O, open(f"{HERE}/results/sae_nano.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__": main()
