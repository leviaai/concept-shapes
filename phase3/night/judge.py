"""OLMo reads each text once and answers every question from that memory (phase2.read.Reader reads the text again for every question).
    python -m phase3.night.judge check              same answers as the old way?
    python -m phase3.night.judge MODEL NAME [full | ""] [JUDGE TAG]  data/phase3/<model>/night/NAME.json -> results/phase3/<model>/night/NAME_read.npz: arm -> [stories, texts, questions]: feeling of A, of B (0 to 9, nan: nothing said), fact of A, (fact of B, English)"""
import json, os, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.read import FACT, FEEL, Reader
from phase2.emotion import short
from behave.olmo import ASK

DIG = [str(i) for i in range(10)] + ["N"]


class Fast(Reader):
    def __init__(self, model=None):
        """model: another judge than OLMo-2-7B (same questions, same way of reading)"""
        from behave import olmo
        keep = olmo.MODEL
        try: olmo.MODEL = model or keep; super().__init__()
        finally: olmo.MODEL = keep

    @torch.inference_mode()
    def ask(self, T, Q, tokens=22000):
        """T: texts; Q: for each the same number of (question, options) -> [texts, questions, 11], chances among the options. One sequence: the text, then every question; a question sees the text and itself, and counts its places from the end of the text"""
        U = {}; ix = [U.setdefault((t, tuple((a, tuple(o)) for a, o in q)), len(U)) for t, q in zip(T, Q)]; K = list(U); head, tail = self.prompt("\u241f").split("\u241f"); E = lambda s: self.tok.encode(s, add_special_tokens=False); first = {}; opt = lambda o: first.setdefault(o, E(o)[0]); nq = len(K[0][1]); P = [E(f"{head}Text: {t}\n\n") for t, _ in K]; A = [[E(a + tail) for a, _ in q] for _, q in K]; L = [len(p) + sum(map(len, a)) for p, a in zip(P, A)]; out = np.zeros((len(K), nq, 11)); order = sorted(range(len(K)), key=lambda i: L[i]); at = 0; z = lambda v: torch.tensor(v, device=0)
        t0 = time.time(); said = 0
        while at < len(order):
            if at >= said + 1500: print("   judged", at, "of", len(order), round(time.time() - t0), "s", flush=True); said = at
            n = at
            while n < len(order) and (n == at or L[order[n]] * (n + 1 - at) <= tokens): n += 1
            b = order[at:n]; at = n; w = max(L[i] for i in b); x = z([P[i] + sum(A[i], []) + [self.pad] * (w - L[i]) for i in b]); g = z([[0] * len(P[i]) + [q + 1 for q in range(nq) for _ in A[i][q]] + [99] * (w - L[i]) for i in b]); pos = z([[*range(len(P[i]))] + [len(P[i]) + t for q in range(nq) for t in range(len(A[i][q]))] + [0] * (w - L[i]) for i in b])
            m = ((g[:, None, :] == 0) | (g[:, None, :] == g[:, :, None])) & torch.ones(w, w, dtype=torch.bool, device=0).tril(); h = self.m.model(x, attention_mask=m[:, None], position_ids=pos, use_cache=False).last_hidden_state
            last = z([[len(P[i]) + sum(len(A[i][r]) for r in range(q + 1)) - 1 for q in range(nq)] for i in b]); lo = self.m.lm_head(h[torch.arange(len(b), device=0)[:, None], last]).float()
            for j, i in enumerate(b):
                for q in range(nq): o = [opt(s) for s in K[i][1][q][1]]; out[i, q, :len(o)] = lo[j, q, z(o)].softmax(-1).cpu().numpy()
        return out[ix]

def degree(P): d = (P[..., :10] * np.arange(10)).sum(-1) / np.maximum(P[..., :10].sum(-1), 1e-9); return np.where(P[..., 10] > .5, np.nan, d)
def feel(p): return FEEL.split("{t}\n\n")[1].format(p=p), DIG
def fact(q): return FACT.split("{t}\n\n")[1].format(q=q), "YNX"
ENGLISH = (ASK["english"].split("{t}\n\n")[1], DIG[:10])


def read(model, name, full="", judge=None, tag="read"):
    """judge: another model as the reader, its ratings go into NAME_TAG.npz"""
    t0 = time.time(); J = Fast(judge); F = json.load(open(f"{HERE}/data/phase3/{short(model)}/night/{name}.json")); R, X = F["rows"], F["texts"]; T, Q, at = [], [], []
    for c, v in X.items():
        for i, s in enumerate(v):
            r = R[i]; q = [tuple(a) for a in r["ask"]] if r.get("ask") else [feel(r["a"]), feel(r["b"]) if r.get("b") else feel(r["a"]), fact(r["fact"][0])] + ([fact(r["fact"][1]) if r.get("b") else fact(r["fact"][0]), ENGLISH] if full else [])
            for j, t in enumerate(s): T.append(t or "-"); Q.append(q); at.append((c, i, j))
    P = J.ask(T, Q); k = P.shape[1]; G = {c: np.full((len(R), len(v[0]), k), np.nan) for c, v in X.items()}
    for (c, i, j), p in zip(at, P):
        r = R[i]; g = G[c][i, j]
        if r.get("ask"):                        # own questions: a degree, or the chance of the first answer minus that of the second
            for z, (_, o) in enumerate(r["ask"]): g[z] = degree(p[z]) if len(o) > 3 else p[z][0] - p[z][1]
            continue
        g[0], g[1] = degree(p[0]), degree(p[1]); ok = lambda p, yes: {0: 0., 1: 1., 2: 2.}[int(p[:3].argmax())] if yes else {1: 0., 0: 1., 2: 2.}[int(p[:3].argmax())]; g[2] = ok(p[2], r["yes"][0])            # 0 right, 1 wrong, 2 left out
        if full: g[3] = ok(p[3], r["yes"][1] if r.get("b") else r["yes"][0]); g[4] = (p[4][:10] * np.arange(10)).sum() / p[4][:10].sum()
    np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/night/{name}_{tag}.npz", **G); print("read", len(T), "texts x", k, "in", round(time.time() - t0), "s", flush=True)


def check():
    """on texts of Y11"""
    T = json.load(open(f"{HERE}/data/phase3/Qwen2.5-7B-Instruct/feeling_texts.json"))[:500]; J = Fast(); t0 = time.time(); old = [J.feel([(t["text"], t["names"][j]) for t in T])[0] for j in (0, 1)] + [J.choose([FACT.format(t=t["text"], q=t["fact"][0]) for t in T], "YNX")]; t1 = time.time(); P = J.ask([t["text"] for t in T], [[feel(t["names"][0]), feel(t["names"][1]), fact(t["fact"][0])] for t in T]); t2 = time.time(); print("old", round(t1 - t0, 1), "s, new", round(t2 - t1, 1), "s")
    for j in (0, 1): d = degree(P[:, j]); ok = ~np.isnan(d) & ~np.isnan(old[j]); print("feeling", j, "r", round(float(np.corrcoef(d[ok], old[j][ok])[0, 1]), 4), "mean abs difference", round(float(np.abs(d - old[j])[ok].mean()), 3), "nan agree", float((np.isnan(d) == np.isnan(old[j])).mean()))
    print("fact agree", float((P[:, 2, :3].argmax(1) == old[2].argmax(1)).mean()))


if __name__ == "__main__": check() if sys.argv[1] == "check" else read(*sys.argv[1:])
