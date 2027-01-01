"""python -m shapes.confounds    -> results/confounds.json      (CPU, from the recordings)
Three doubts about the shapes, each with a measurement of its own:
  rare      is the bend of a scale only how RARE its end words are? log frequency (wordfreq, Zipf scale) is taken out of every component first (geometry.py `beside`), from the real and the shuffled orders alike
  angles    the emotion ring with other angles: those of concepts.py (written from memory), recomputed from the sorting counts of Russell 1980 (36 people, as reprinted in arXiv 2606.16843, table 2: circular mean over the eight categories),
            and from the ratings of 13,915 words by other people (Warriner, Kuperman, Brysbaert 2013: valence and arousal)
  rated     the same words on the two rated axes, as two lines: is the ring more than valence?"""
import csv, json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .concepts import ALL, BY_NAME
from .geometry import analyse, gram
from .record import DATA, HERE, workers
from .survey import MID

# how often 36 people put each word into: pleasure, excitement, arousal, distress, misery, depression, sleepiness, contentment (0, 45, ... 315 degrees)
SORTED = dict(happy=(21, 8, 2, 0, 0, 0, 0, 5), delighted=(15, 16, 3, 0, 0, 0, 0, 2), excited=(2, 29, 5, 0, 0, 0, 0, 0), tense=(0, 8, 18, 9, 0, 1, 0, 0), angry=(0, 5, 21, 5, 3, 2, 0, 0), afraid=(0, 2, 11, 22, 0, 1, 0, 0), annoyed=(0, 1, 12, 14, 4, 4, 0, 1), distressed=(0, 0, 4, 25, 5, 2, 0, 0), miserable=(0, 0, 0, 3, 23, 10, 0, 0),
              sad=(0, 0, 0, 10, 6, 19, 0, 1), depressed=(0, 0, 0, 4, 7, 24, 0, 1), bored=(0, 0, 0, 3, 2, 14, 17, 0), tired=(0, 0, 0, 0, 1, 1, 34, 0), sleepy=(0, 0, 0, 0, 1, 0, 32, 3), calm=(4, 0, 0, 0, 0, 0, 3, 29), relaxed=(6, 0, 0, 0, 0, 0, 4, 26), content=(6, 1, 0, 0, 0, 0, 0, 29))
# mean valence and arousal, 1 to 9
RATED = dict(happy=(8.47, 6.05), delighted=(7.74, 5.0), excited=(8.11, 6.43), tense=(2.75, 5.32), angry=(2.53, 6.2), afraid=(2.25, 5.12), annoyed=(2.8, 5.29), distressed=(3.38, 6.28), miserable=(2.6, 5.06), sad=(2.1, 3.49), depressed=(2.27, 4.25), bored=(2.95, 3.65), tired=(4.29, 3.67), sleepy=(4.36, 3.04), calm=(6.89, 1.67), relaxed=(7.25, 2.49), content=(6.7, 3.17))


def russell(): W = list(BY_NAME["emotion wheel"].values); return [float(np.degrees(np.angle((np.array(SORTED[w]) * np.exp(1j * np.pi / 4 * np.arange(8))).sum())) % 360) for w in W]


def rated(): X = np.array([RATED[w] for w in BY_NAME["emotion wheel"].values]); X = (X - X.mean(0)) / X.std(0); return X


def one(a): K, kw = a; return analyse(K, shuffles=2000, **kw)


def main(models):
    from wordfreq import zipf_frequency
    f = f"{HERE}/results/confounds.json"; O = json.load(open(f)) if os.path.exists(f) else {}; ring = BY_NAME["emotion wheel"]; X = rated(); A = {"from memory": ring.coord, "recounted": russell(), "rated by others": (np.degrees(np.arctan2(X[:, 1], X[:, 0])) % 360).tolist()}; O["angles"] = {k: dict(zip(ring.values, np.round(v, 1).tolist())) for k, v in A.items()}
    for m in models:
        Z = np.load(f"{DATA}/{m}.npz"); L = Z["layers"]; mid = [i for i, d in enumerate(L) if MID[0] <= d <= MID[1]]; jobs, key = [], []
        for c in ALL:
            if c.name not in Z or c.cyclic and c.name != "emotion wheel": continue
            fr = [zipf_frequency(v, "en") for v in c.values]
            for i in mid:
                K = gram(Z[c.name][:, :, 0, i])
                if c.name == "emotion wheel":
                    for k, v in A.items(): jobs.append((K, dict(coord=v, period=360, cyclic=True))); key.append((c.name, k))
                    jobs.append((K, dict(coord=A["recounted"], period=360, cyclic=True, beside=[X[:, 0]]))); key.append((c.name, "recounted, valence taken out")); jobs.append((K, dict(coord=X[:, 1].tolist()))); key.append((c.name, "arousal as a line")); jobs.append((K, dict(coord=X[:, 1].tolist(), beside=[X[:, 0]]))); key.append((c.name, "arousal as a line, valence taken out"))
                elif c.kind == "graded" or c.kind == "control":
                    jobs += [(K, dict(coord=c.coord)), (K, dict(coord=c.coord, beside=[fr])), (K, dict(coord=fr))]; key += [(c.name, "plain"), (c.name, "frequency taken out"), (c.name, "frequency as the order")]
        with ProcessPoolExecutor(workers(), mp_context=mp.get_context("spawn")) as e: R = list(e.map(one, jobs, chunksize=4))
        by = {}; [by.setdefault(k, []).append(r) for r, k in zip(R, key)]; T = {}
        for (n, k), r in by.items(): T.setdefault(n, {})[k] = {q: {s: round(float(np.median([x[q][s] for x in r])), 4) for s in ("strength", "read", "p", "p_read")} for q in r[0]}
        O[m] = T; print("\n" + m)
        for n, t in T.items():
            if n == "emotion wheel": print("  emotion ring: " + " | ".join(f"{k}: " + ", ".join(f"{q} {v['read']:.2f} (p {v['p_read']:.3f})" for q, v in r.items() if q != "bend") for k, r in t.items())); continue
            s = np.array(BY_NAME[n].coord, float); f = np.array([zipf_frequency(v, "en") for v in BY_NAME[n].values]); z = (s - s.mean()) ** 2; z = z - z.mean(); cor = float(np.corrcoef(z - np.polyval(np.polyfit(s, z, 1), s), f)[0, 1]); t["bend against frequency"] = round(cor, 3)
            print(f"  {n:18s} bend and frequency r {cor:+.2f} | bend {t['plain']['bend']['read']:5.2f} (p {t['plain']['bend']['p_read']:.3f}) -> without frequency {t['frequency taken out']['bend']['read']:5.2f} (p {t['frequency taken out']['bend']['p_read']:.3f}) | line {t['plain']['line']['read']:5.2f} -> {t['frequency taken out']['line']['read']:5.2f} | frequency itself {t['frequency as the order']['line']['read']:5.2f}")
    json.dump(O, open(f"{HERE}/results/confounds.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1:] or ["Qwen2.5-1.5B-Instruct-packed", "Qwen2.5-7B-Instruct-packed", "Qwen2.5-14B-Instruct-packed", "Mistral-5-Nano-mean"])
