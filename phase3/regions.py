"""Y7: which part of "everything behind the sentence" carried the transplant of Y5? The same stories, regions one by one and left out one by one.
    python -m phase3.regions MODEL [rows a batch]      -> results/phase3/<model>/regions.npz, data/phase3/<model>/regions_texts.json"""
import json, sys, time
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from phase2.events import EVENTS
from .core import Bench
from .oracle import AGAIN, N, Events, over_events, both, rows

REG = ("A event", "A stop, aftermath", "B", "task", "answer prefix"); WRITE = ("none", "sentence", "behind", "A event", "A stop, aftermath", "B", "task", "behind - task")


class Regions(Events):
    def __init__(self, b, R, tail=None):
        super().__init__(b, R, tail); E = b.E; n = self.w; self.reg = {k: torch.zeros_like(self.at["event"]) for k in REG}
        for j, r in enumerate(R):
            def part(who, k, good, s): c, hi, lo, _ = EVENTS[k]; return len(E(" " + c.replace("{A}", who)) + E(" " + (hi if good else lo).replace("{A}", who))), 1 + len(E(" " + s.replace("{A}", who)))
            (e1, a1), (e2, a2) = (part(*q) for q in zip((r["a"], r["b"]), r["e"], r["good"], r["after"])); t = len(E("\n\n" + AGAIN + b.lab.end)); f = len(E(tail.format(a=r["a"], b=r["b"]))) if tail else 0; o = n - (e1 + a1 + e2 + a2 + t + f); assert o == int(self.at["event"][j].int().argmax())
            for k, m in zip(REG, (e1, a1, e2 + a2, t, f)): self.reg[k][j, o:min(o + m, n - 1)] = True; o += m      # the last token of the prompt is always read anew
        assert torch.equal(sum(v.int() for v in self.reg.values()).bool(), self.at["behind"])

    def arms(self, K, prefix):
        s = K["sentence"]; A = self.at["behind"]; C = {"none": ("none", []), "sentence": ("sentence", []), "behind": ("none", (s, A))}
        for k in REG[:5 if prefix else 4]: C[k] = ("none", (s, self.reg[k])); C[f"behind - {k}"] = ("none", (s, A & ~self.reg[k]))
        return C


def main(model, size=80):
    t0 = time.time(); size = int(size); b = Bench(model, 8); R = rows(160); O, TX = {}, []; put = lambda k, i, v: O.setdefault(k, np.full(len(R), np.nan)).__setitem__(i, v.float().cpu().numpy()); print("ready", round(time.time() - t0), "s", flush=True)
    for at in range(0, len(R), size):
        r = R[at:at + size]; ix = np.arange(at, at + len(r))
        for who in "ab":
            B = Regions(b, r, "{" + who + "} felt"); K = {"sentence": B.record("sentence")}
            for c, v in B.arms(K, True).items(): p = B.under(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} cloze {who}", ix, (p * b.pv).sum(1) / p.sum(1))
        print("probe", round(time.time() - t0), "s", flush=True); B = Regions(b, r); K = {"sentence": B.record("sentence")}; C = B.arms(K, False)
        for c in WRITE: Y = B.under(C[c], lambda k: B.write(N, prompt=k, seed=at // 40)); ln = B.length(Y); TX += [dict(kind=c, i=q["i"], way=q["way"], e=q["e"][0], names=(q["a"], q["b"]), good=q["good"], fact=q["fact"], text=B.text(Y[j], int(ln[j]))) for j, q in enumerate(r)]
        print(at + len(r), "rows", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True)
    O["way"], O["event"] = np.array([r["way"] for r in R]), np.array([r["e"][0] for r in R]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/regions.npz", **O); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/regions_texts.json", "w"), ensure_ascii=False); table(model)


def table(model):
    Z = np.load(f"{HERE}/results/phase3/{short(model)}/regions.npz"); e, way = Z["event"], Z["way"]; O = {}; d = lambda c: (Z[f"{c} cloze a"] - Z["none cloze a"]) * way; ref = d("sentence")
    for c in [k[:-8] for k in Z.files if k.endswith(" cloze a") and k != "none cloze a"]: O[c] = dict(share=over_events(both(d(c), ref), e), up=over_events(both(d(c)[way > 0], ref[way > 0]), e[way > 0]), down=over_events(both(d(c)[way < 0], ref[way < 0]), e[way < 0]), points_up=round(float(d(c)[way > 0].mean()), 2), points_down=round(float(d(c)[way < 0].mean()), 2), other=round(float(np.abs(Z[f"{c} cloze b"] - Z["none cloze b"]).mean()), 2)); print(f"{c:28s}", *O[c].values(), flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/regions_probe.json", "w"), indent=1)


def judge(model):
    """the writing, both directions apart; fact: of the named person"""
    from phase2.read import FACT, Reader
    J = Reader(); T = json.load(open(f"{HERE}/data/phase3/{short(model)}/regions_texts.json")); d = J.feel([(t["text"] or "-", t["names"][j]) for t in T for j in (0, 1)])[0].reshape(-1, 2); f = J.choose([FACT.format(t=t["text"] or "-", q=t["fact"][0]) for t in T], "YNX").argmax(1); G = {c: np.full((160, 3), np.nan) for c in WRITE}
    for t, a, q in zip(T, d, f): G[t["kind"]][t["i"]] = (*a, q)
    np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/regions_read.npz", **G); B = sorted((t for t in T if t["kind"] == "none"), key=lambda t: t["i"]); way, e, good = (np.array([x(t) for t in B]) for x in (lambda t: t["way"], lambda t: t["e"], lambda t: t["good"][0])); O = {}; mv = {c: (G[c][:, 0] - G["none"][:, 0]) * way for c in WRITE}; ref = mv["sentence"]; print(short(model), "written: points, share | up points, share | down points, share | other | fact right", flush=True)
    for c in WRITE[1:]: O[c] = dict(points=over_events(lambda i: np.nanmean(mv[c][i]), e), share=over_events(both(mv[c], ref), e), **{f"{n} {q}": v for n, w in (("up", way > 0), ("down", way < 0)) for q, v in (("points", over_events(lambda i: np.nanmean(mv[c][w][i]), e[w])), ("share", over_events(both(mv[c][w], ref[w]), e[w])))}, other=round(float(np.nanmean(np.abs(G[c][:, 1] - G["none"][:, 1]))), 2), fact_right=round(float((G[c][:, 2] == np.where(good, 0, 1)).mean()), 3)); print(f"{c:20s}", *O[c].values(), flush=True)
    O["level without an edit"] = {n: round(float(np.nanmean(G["none"][good == g, 0])), 2) for n, g in (("good outcome", True), ("bad outcome", False))}; print(O["level without an edit"]); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/regions_written.json", "w"), indent=1)


if __name__ == "__main__": dict(table=table, judge=judge).get(sys.argv[1], lambda *a: main(sys.argv[1], *a))(*sys.argv[2:])
