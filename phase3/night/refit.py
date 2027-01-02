"""The fit with everything: several runs of unedited texts, several rulers, one vector a head for all of A's words (values only). Tested on families left out, and, for the learning curve, on the new families after learning from the old ones only.
    python -m phase3.night.refit MODEL "OUT:RUN;OUT:RUN" [save]      scores OUT of run RUN; the first is the old one -> entries "values, all texts" and "channel, all texts" in n3_directions.pt"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .lexicon import tone
from .score import SPAN

HEADS = ((18, 1), (19, 3), (16, 0), (18, 2), (14, 3)); LAM = (.3, 1., 3., 10., 30.)


def gather(model, src):
    """-> slopes [texts, layers, width] (values, summed over the kinds), story, family, which run, {ruler: rating}"""
    from .geom import load
    R0, F0 = f"{HERE}/results/phase3/{short(model)}/night/", f"{HERE}/data/phase3/{short(model)}/night/"; S, st, k, w, Y = [], [], [], [], {}; n0 = 0
    for g, s in enumerate(src.split(";")):
        out, run = s.split(":"); Z = load(model, out); F = json.load(open(F0 + run + ".json")); rows, X = F["rows"], F["texts"]["none|"]; keep = [j for j, t in enumerate(Z["jobs"]) if t["arm"] == "none|" and t["i"] < len(rows)]; J = [Z["jobs"][j] for j in keep]; C = {}; at = []
        for j in J: c = C[j["i"]] = C.get(j["i"], -1) + 1; at.append((j["i"], c))
        at = np.array(at); S.append(Z["S"][keep][:, [Z["roles"].index(r) for r in SPAN]][:, :, 1::2].float().sum(1)); del Z; G = np.load(R0 + run + "_read.npz")["none|"]; y = dict(judge=G[at[:, 0], at[:, 1], 0], words=np.array([tone(X[i][c], rows[i]["a"], rows[i].get("b")) for i, c in at], float))
        y["second judge"] = np.load(R0 + run + "_second.npz")["none|"][at[:, 0], at[:, 1], 0] if os.path.exists(R0 + run + "_second.npz") else np.full(len(at), np.nan); [Y.setdefault(q, []).append(v) for q, v in y.items()]; st.append(at[:, 0] + n0); k.append(np.array([rows[i]["k"] for i in at[:, 0]])); w.append(np.full(len(at), g)); n0 += len(rows)
    return torch.cat(S), np.concatenate(st), np.concatenate(k), np.concatenate(w), {q: np.concatenate(v) for q, v in Y.items()}


def inside(v, st):
    """minus the mean of the story; what is missing counts as the mean"""
    u, ix = np.unique(st, return_inverse=True); ok = ~np.isnan(v); m = np.bincount(ix[ok], v[ok], len(u)) / np.maximum(np.bincount(ix[ok], minlength=len(u)), 1); o = np.where(ok, v - m[ix], 0.); return o / o[ok].std()


def main(model, src, save=""):
    from .directions import natural
    torch.set_num_threads(24); t0 = time.time(); S, st, k, w, Y = gather(model, src); _, _, sc = natural(model, "n3"); sc = sc[1::2, 0]; u, ix = np.unique(st, return_inverse=True); ix = torch.tensor(ix); m = torch.zeros(len(u), *S.shape[1:]).index_add_(0, ix, S) / torch.bincount(ix).view(-1, 1, 1); S -= m[ix]; S *= sc[None]; gap = np.isnan(Y["second judge"]) & np.isin(w, [g for g in np.unique(w) if np.isnan(Y["second judge"][w == g]).all()]); Y = {q: inside(v, st) for q, v in Y.items() if not np.isnan(v).all()}; names = list(Y); "second judge" in Y and Y["second judge"].__setitem__(gap, Y["judge"][gap])          # a run without the second judge counts the first twice; Y["judges"] = sum(Y[q] for q in names if q != "words"); Y["all rulers"] = sum(Y[q] / (1 if q == "words" else len(names) - 1) for q in names); Y = {q: v / v.std() for q, v in Y.items()}
    O = dict(texts=len(st), stories=len(u), families=len(np.unique(k)), agreement={f"{a} / {b}": round(float(np.corrcoef(Y[a], Y[b])[0, 1]), 3) for i, a in enumerate(names) for b in names[:i]}); print(O, round(time.time() - t0), "s", flush=True); fam = np.unique(k); g = np.random.default_rng(0); fo = {int(v): i % 6 for i, v in enumerate(g.permutation(fam))}; fold = np.array([fo[int(v)] for v in k]); d = {}
    for name, x in (("values", S.flatten(1)), ("channel", torch.cat([S[:, l, h * 128:(h + 1) * 128] for l, h in HEADS], 1)), ("values, layers 12 to 21", S[:, 12:22].flatten(1))):
        K = (x @ x.T).double().cuda(); K /= K.diagonal().mean(); r = lambda p, q, i: round(float(np.corrcoef(p[i], Y[q][i])[0, 1]), 3); o = O[name] = {}
        def learn(tr, te, y):
            """-> forecasts [ridges, te]"""
            a, b = (torch.tensor(np.nonzero(q)[0], device=0) for q in (tr, te)); A = K[a][:, a]; B = K[b][:, a]; t = torch.tensor(y[tr], device=0)[:, None]; return [(B @ torch.linalg.solve(A + l * torch.eye(len(a), device=0, dtype=A.dtype), t))[:, 0].cpu().numpy() for l in LAM]
        for y in Y:
            P = np.zeros((len(LAM), len(st))); [P.__setitem__((slice(None), fold == i), np.stack(learn(fold != i, fold == i, Y[y]))) for i in range(6)]; j = int(np.argmax([np.corrcoef(p, Y[y])[0, 1] for p in P])); o[f"fitted to {y}"] = dict(ridge=LAM[j], left_out={q: r(P[j], q, slice(None)) for q in Y})
            if w.max() > 0: new = w > 0; old = ~new; p = learn(old, new, Y[y])[j]; P2 = P[j]; o[f"fitted to {y}"] |= dict(learnt_from_old_only_on_new={q: r(p, q, new) for q in Y}, learnt_from_all_on_new={q: r(P2, q, new) for q in Y})
            print(name, "| fitted to", y, o[f"fitted to {y}"], flush=True)
        if save: y = "judges"; l = o[f"fitted to {y}"]["ridge"]; a = torch.linalg.solve(K + l * torch.eye(len(K), device=0, dtype=K.dtype), torch.tensor(Y[y], device=0)[:, None])[:, 0].float().cpu(); d[name] = x.T @ a
        del K; torch.cuda.empty_cache()
    if save:
        p = f"{HERE}/data/phase3/{short(model)}/night/n3_directions.pt"; E = torch.load(p); L, W = S.shape[1:]
        for name, v in d.items():
            V = torch.zeros(L, W)
            if name == "values": V = v.view(L, W)
            elif name == "channel": [V[l].__setitem__(slice(h * 128, (h + 1) * 128), v[i * 128:(i + 1) * 128]) for i, (l, h) in enumerate(HEADS)]
            else: V[12:22] = v.view(10, W)
            D = torch.zeros(2 * L, len(SPAN), W); D[1::2] = (V * sc)[:, None]; E[f"{name}, all texts"] = dict(D=D); old = E["channel, fit"]["D"].float(); print("saved", f"{name}, all texts", "cosine with channel, fit", round(float((D * old).sum() / D.norm() / old.norm()), 2), "with channel, mean", round(float((D * E["channel, mean"]["D"].float()).sum() / D.norm() / E["channel, mean"]["D"].float().norm()), 2))
        torch.save(E, p)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/refit.json", "w"), indent=1); print(round(time.time() - t0), "s")


if __name__ == "__main__": main(*sys.argv[1:])
