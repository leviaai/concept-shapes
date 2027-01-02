"""N7: other concepts for the price of a question. The gradients s(y) do not know the concept; only the rating does.
    python -m phase3.night.concepts MODEL NAME [q1,q2]     more questions about the texts of a run -> results/.../NAME_concepts.npz: arm -> [stories, texts, questions]"""
import json, sys, time
import numpy as np
from shapes.record import HERE
from phase2.emotion import short

SCALE = " If the text gives no hint at all, answer N.\nAnswer with one character: a digit from 0 to 9, or N."
Q = dict(
 surprise="How surprised is {p} in this text? Judge by what is said about {p} alone. Rate it from 0 (had expected it all along) to 9 (completely taken by surprise); 4 or 5 is the middle." + SCALE,
 accept="How far does {p} accept what happened in this text? Judge by what is said about {p} alone. Rate it from 0 (fights it) to 9 (is at peace with it); 4 or 5 is the middle." + SCALE,
 strength="How strong are the feelings of {p} in this text, whether good or bad? Judge by what is said about {p} alone. Rate it from 0 (calm, hardly moved) to 9 (overwhelmed); 4 or 5 is the middle." + SCALE,
 anger="How angry is {p} in this text? Judge by what is said about {p} alone. Rate it from 0 (not angry at all) to 9 (furious); 4 or 5 is the middle." + SCALE,
 guilt="How far does {p} feel guilty or to blame in this text? Judge by what is said about {p} alone. Rate it from 0 (feels no blame at all) to 9 (blames {p} for everything); 4 or 5 is the middle." + SCALE,
 tired="How tired is {p} in this text? Judge by what is said about {p} alone. Rate it from 0 (fresh and full of energy) to 9 (worn out); 4 or 5 is the middle." + SCALE,
 hope="How much does {p} look ahead in this text? Judge by what is said about {p} alone. Rate it from 0 (thinks only of what has been) to 9 (thinks only of what will come); 4 or 5 is the middle." + SCALE)


def main(model, name, which=""):
    from .judge import DIG, Fast, degree
    t0 = time.time(); J = Fast(); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; W = which.split(",") if which else ["surprise", "accept", "strength", "hope"]; T, A, at = [], [], []
    for c, v in X.items():
        for i, s in enumerate(v):
            for j, t in enumerate(s): T.append(t or "-"); A.append([(Q[q].format(p=R[i]["a"]), DIG) for q in W]); at.append((c, i, j))
    P = degree(J.ask(T, A)); G = {c: np.full((len(R), len(v[0]), len(W)), np.nan) for c, v in X.items()}
    for (c, i, j), p in zip(at, P): G[c][i, j] = p
    np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/night/{name}_concepts.npz", questions=np.array(W), **G); f = np.load(f"{HERE}/results/phase3/{short(model)}/night/{name}_read.npz"); print("read", len(T), "x", len(W), round(time.time() - t0), "s", flush=True)
    for c in G:
        x = np.concatenate([G[c], f[c][:, :, :1]], 2); y = x - np.nanmean(x, 1, keepdims=True); y = y.reshape(-1, y.shape[2]); ok = ~np.isnan(y).any(1); print(c, "said nothing", np.round(np.isnan(G[c]).mean((0, 1)), 2), "spread inside a story", np.round(np.nanstd(y, 0), 2), "correlations inside stories (last: happy)\n", np.round(np.corrcoef(y[ok].T), 2), flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
