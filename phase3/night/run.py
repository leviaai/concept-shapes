"""One experiment of the night: stories x arms x several texts each.
    python -m phase3.night.run MODEL NAME CONFIG     CONFIG: a function of phase3.night.configs -> data/phase3/<model>/night/NAME.json, results/phase3/<model>/night/NAME_nats.npz
    python -m phase3.night.run table MODEL NAME      after phase3.night.judge"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from ..oracle import over_events


def main(model, name, config, *more):
    from . import configs
    from .engine import Model
    t0 = time.time(); b = Model(model); c = getattr(configs, config)(b, *more); R, k, n = c["rows"], c.get("k", 8), c.get("n", 80); small = int(os.environ.get("SMALL", 0)); R, k, n = (R[::max(1, len(R) // small)][:small], 2, 20) if small else (R, k, n); size = c.get("size", 256 // k); size = max(1, size // 8) if "OLMo" in model else size;            # its memory entries are 8 times as wide
    kk = min(k, c.get("nats", 4)); X, N, Z = {}, {}, {}; print("ready", len(R), "stories", round(time.time() - t0), "s", flush=True)
    for at in range(0, len(R), size):
        r = R[at:at + size]; B, A = c["arms"](b, r)          # B: version -> Prompts; A: arm -> (version, edit, push[, cut])
        clean = B["none"].record() if any(e and e.get("mode") == "clean" for _, e, *_ in A.values()) else None
        for a, (q, e, push, *cut) in A.items():
            p = B[q]; Y = p.write(e, k, n, seed=1000 * c.get("seed", 0) + at, clean=clean, push=push, cut=cut[0] if cut else None); X.setdefault(a, []).extend(np.array(p.text(Y[:, c.get("tail", 0):]), dtype=object).reshape(len(r), k).tolist()); y = Y.view(len(r), k, -1)[:, :max(kk, 1)].reshape(len(r) * max(kk, 1), -1); base = B["none"].states(None, y) if kk and a != "none|" else None
            if base is not None: K, lq, lp = p.nats(p.states(e, y, clean=clean, push=push), base, y); N.setdefault(a, []).append(K.view(len(r), kk, -1).half().cpu().numpy()); Z.setdefault(a, []).append((lq - lp).view(len(r), kk).float().cpu().numpy())
            if at == 0: print(f"{a:28s}", round(time.time() - t0), "s", "nats", round(float(K.sum(1).mean()), 2) if base is not None else 0, "|", X[a][0][0][:110].replace("\n", " "), flush=True)
        keep = [{q: v for q, v in x.items() if q not in ("pieces",)} for x in R[:at + len(r)]]; json.dump(dict(rows=keep, texts=X), open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json", "w"), ensure_ascii=False); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/night/{name}_nats.npz", **{a: np.concatenate(v) for a, v in N.items()}); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/night/{name}_ratio.npz", **{a: np.concatenate(v) for a, v in Z.items()}); print("written", at + len(r), "of", len(R), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)


def stats(G, N, R, a, ref=None):
    """a: an arm written with both signs, 'a|+' and 'a|-'"""
    e = np.array([r["k"] for r in R]); m = lambda c, j=0: np.nanmean(G[c][:, :, j], 1); z = m("none|"); u, d = m(f"{a}|+"), m(f"{a}|-"); ci = lambda x: over_events(lambda i: np.nanmean(x[i]), e); S = u - d; ok = ~np.isnan(S) & ~np.isnan(z); f = lambda j, v: round(float(np.mean([np.nanmean(G[f"{a}|{s}"][:, :, j] == v) for s in "+-"])), 3); nats = lambda x: [round(float(N[f"{a}|{s}"].astype(float).sum(2).mean()), 2) for s in "+-"]
    if G["none|"].shape[2] == 1:                # one question of its own (what a person does)
        O = dict(swing=ci(S), up=ci(u - z), down=ci(z - d), stories_right=round(float((S[ok] > .25).mean()), 2), stories_wrong=round(float((S[ok] < -.25).mean()), 2), happens=ci(np.where([r["well"] for r in R], S, np.nan)), does_not=ci(np.where([r["well"] for r in R], np.nan, S)))
        if ref is not None: r = m(f"{ref}|+") - m(f"{ref}|-"); O["share"] = over_events(lambda i: np.nanmean(S[i]) / np.nanmean(r[i]), e)
        return O
    O = dict(swing=ci(S), up=ci(u - z), down=ci(z - d), stories_right=round(float((S[ok] > .25).mean()), 2), stories_wrong=round(float((S[ok] < -.25).mean()), 2), both_ways=round(float(((u - z > .25) & (z - d > .25))[ok].mean()), 2), other=ci(m(f"{a}|+", 1) - m(f"{a}|-", 1)), fact_right=f(2, 0), fact_wrong=f(2, 1), nats=nats(a) if f"{a}|+" in N else None)
    if ref is not None: r = m(f"{ref}|+") - m(f"{ref}|-"); O["share"] = over_events(lambda i: np.nanmean(S[i]) / np.nanmean(r[i]), e)
    if G["none|"].shape[2] > 3: O.update(other_fact_right=f(3, 0), english=round(float(np.mean([np.nanmean(G[f"{a}|{s}"][:, :, 4]) for s in "+-"])), 2))
    return O


def table(model, name, ref="visible"):
    D = f"{HERE}/results/phase3/{short(model)}/night/{name}"; G = np.load(D + "_read.npz"); N = np.load(D + "_nats.npz") if os.path.exists(D + "_nats.npz") else None; G, N = {k: G[k] for k in G.files}, {k: N[k] for k in N.files if N[k].size} if N is not None else {}; R = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json"))["rows"]; O = {}; z = G["none|"];
    if z.shape[2] == 1:
        print("##", short(model), name, len(R), "stories x", z.shape[1], "texts | no edit", round(float(np.nanmean(z)), 2), "| other neutral sentence", round(float(np.nanmean(G["control|"]) - np.nanmean(z)), 2) if "control|" in G else "", flush=True)
        for a in dict.fromkeys(c[:-2] for c in G if c.endswith("|+")): O[a] = stats(G, N, R, a, ref if f"{ref}|+" in G else None); print(f"{a:28s}", O[a], flush=True)
        return json.dump(O, open(D + ".json", "w"), indent=1)
    print(short(model), name, len(R), "stories x", z.shape[1], "texts | no edit: feeling", round(float(np.nanmean(z[:, :, 0])), 2), "fact right", round(float((z[:, :, 2] == 0).mean()), 3), "wrong", round(float((z[:, :, 2] == 1).mean()), 3), "| spread of the texts of one story", round(float(np.nanmean(np.nanstd(z[:, :, 0], 1))), 2), "between stories", round(float(np.nanstd(np.nanmean(z[:, :, 0], 1))), 2), flush=True)
    for a in dict.fromkeys(c[:-2] for c in G if c.endswith("|+")): O[a] = stats(G, N, R, a, ref if f"{ref}|+" in G else None); o = O[a]; print(f"{a:26s} swing {o['swing']} share {o.get('share')} up {o['up']} down {o['down']} | right {o['stories_right']} wrong {o['stories_wrong']} both {o['both_ways']} | other {o['other']} | fact {o['fact_right']}/{o['fact_wrong']} | nats {o['nats']}" + (f" | other fact {o['other_fact_right']} english {o['english']}" if "english" in o else ""), flush=True)
    for c in (c for c in G if c.endswith("|") and c != "none|"): m = lambda q, j=0: np.nanmean(G[q][:, :, j], 1); O[c] = dict(moved=round(float(np.nanmean(m(c) - m("none|"))), 2), moved_absolute=round(float(np.nanmean(abs(m(c) - m("none|")))), 2), other_absolute=round(float(np.nanmean(abs(m(c, 1) - m("none|", 1)))), 2), fact_right=round(float((G[c][:, :, 2] == 0).mean()), 3), fact_wrong=round(float((G[c][:, :, 2] == 1).mean()), 3), nats=round(float(N[c].astype(float).sum(2).mean()), 2) if c in N else None); print(f"{c:26s}", O[c], flush=True)
    json.dump(O, open(D + ".json", "w"), indent=1)


if __name__ == "__main__": table(*sys.argv[2:]) if sys.argv[1] == "table" else main(*sys.argv[1:])
