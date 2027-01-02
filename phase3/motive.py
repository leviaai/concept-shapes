"""Y6: what an event MEANS to a person, moved without its source. Stories from phase3.motives: motive (for, against, none) + bridge + outcome (happens, does not) + aftermath + another person's event + task.
Everything behind the motive is the same tokens; rows are padded on the left and a token's position is its column, so that it also stands at the same position. Keys and values of some entries come from the version with a motive, what follows is read anew.
    python -m phase3.motive MODEL [stories a family] [rows a batch] [seed]      -> results/phase3/<model>/motive.npz, data/phase3/<model>/motive_texts.json
    python -m phase3.motive judge MODEL [file]                                   -> results/phase3/<model>/motive_written.json
    python -m phase3.motive table MODEL"""
import json, os, random, sys, time
import numpy as np, torch
from transformers.cache_utils import DynamicCache
from shapes.record import HERE
from phase2.emotion import short
from phase2.events import AFTER, EVENTS
from phase2.locate import NEW
from .core import Bench
from .motives import BRIDGE, FIRST, M, PLAIN
from .oracle import AGAIN, over_events

N = 80; REG = ("bridge", "outcome", "aftermath", "B", "task"); KEEP = (11, 15, 19, 23)
ARMS = {"outcome": ("outcome",), "stop, aftermath": ("aftermath",), "outcome, aftermath": ("outcome", "aftermath"), "bridge": ("bridge",), "A, all behind the motive": ("bridge", "outcome", "aftermath"), "everything behind": REG}
LATE = {"B, task": ("B", "task")}


def rows(per=2, seed=41, fam=range(FIRST)):
    g = random.Random(seed); R = []
    for v in range(per):
        for k in fam:
            a, b = g.sample(NEW, 2); f = g.randrange(len(EVENTS)); good = g.random() < .5; s = g.sample(AFTER, 2)
            for well in (1, 0): R.append(dict(i=len(R), a=a, b=b, k=k, v=v, well=well, f=f, good=good, after=s, plain=(v % 2, 1 - v % 2)))
    return R


class Story:
    def __init__(self, b, R, tail=None, say=None, task=None):
        self.b, self.rows, self.n = b, R, len(R); E = b.E; X, T = {q: [] for q in ("none", "other", "for", "against")}, []
        for r in R:
            c, want, dread, hi, lo, _, _ = (s.replace("{A}", r["a"]) for s in M[r["k"]]); o, h, l, _ = EVENTS[r["f"]]; B = lambda s: E(" " + s.replace("{A}", r["b"]))
            part = [E(" " + BRIDGE.replace("{A}", r["a"])), E(" " + (hi if r["well"] else lo)), E(".") + E(" " + r["after"][0].replace("{A}", r["a"])), B(o) + B(h if r["good"] else l) + E(".") + B(r["after"][1]), E("\n\n" + (task or AGAIN).replace("{A}", r["a"]) + b.lab.end), E(tail.format(a=r["a"], b=r["b"])) if tail else []]; T.append(part)
            for q, s in say.items() if say else (("none", PLAIN[r["plain"][0]]), ("other", PLAIN[r["plain"][1]]), ("for", want), ("against", dread)): X[q].append(E(b.lab.head) + E(c) + E(" " + s.replace("{A}", r["a"])) + sum(part, []))
        self.w = w = max(len(x) for q in X for x in X[q]); t = lambda v: torch.tensor(v, device=0); pad = b.tok.pad_token_id; self.x = {q: t([[pad] * (w - len(x)) + x for x in X[q]]) for q in X}; self.m = {q: t([[0] * (w - len(x)) + [1] * len(x) for x in X[q]]) for q in X}; self.reg = {k: torch.zeros(self.n, w, dtype=torch.bool, device=0) for k in (*REG, "answer prefix")}; self.end = torch.zeros(self.n, 3, dtype=torch.long, device=0)
        for j, part in enumerate(T):
            o = w - sum(map(len, part))
            for k, p in zip(self.reg, part): self.reg[k][j, o:min(o + len(p), w - 1)] = True; self.end[j] = torch.where(t([k == "outcome", k == "aftermath", k == "task"]), o + len(p) - (0 if k == "outcome" else 1), self.end[j]); o += len(p)
            self.end[j, 2] = min(int(self.end[j, 2]), w - 1)
        self.behind = sum(v.int() for v in self.reg.values()).bool()
        for q in X: assert all(torch.equal(self.x[q][self.behind], self.x["none"][self.behind]) for _ in (0,)); assert (self.m[q][self.behind] == 1).all()
        self.past = {q: (self.m[q] == 1) & ~self.behind for q in X}; self.stop = torch.zeros_like(self.behind); self.stop[torch.arange(self.n, device=0), self.behind.int().argmax(1) - 1] = True
        for q in X: assert torch.equal(self.x[q][self.stop], self.x["none"][self.stop])          # the full stop of the motive's sentence: the same token in the same place in all versions

    def parts(self): return [(l, a) for l in range(len(self.b.lab.L)) for a in ("k_proj", "v_proj")]
    def at(self, regs): return sum(self.reg[k].int() for k in regs).bool()

    def record(self, q, states=False):
        K, S = {}, []; H = [getattr(self.b.lab.L[l].self_attn, a).register_forward_hook(lambda _, __, o, k=(l, a): K.__setitem__(k, o.detach().clone())) for l, a in self.parts()]
        if states: ix = torch.arange(self.n, device=0)[:, None]; H += [self.b.lab.L[l].register_forward_hook(lambda _, __, o: S.append((o[0] if isinstance(o, tuple) else o)[ix, self.end].float().cpu())) for l in KEEP]
        try: self.first(q)
        finally: [h.remove() for h in H]
        return (K, torch.stack(S, 2)) if states else K

    @torch.inference_mode()
    def read(self, q, m=None): return self.b.m(self.x[q], attention_mask=self.m[m or q], position_ids=torch.arange(self.w, device=0).expand(self.n, -1), past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
    def first(self, q, m=None): return self.read(q, m).logits[:, -1].float()

    def under(self, arm, f):
        """arm = (version read, whose mask, keys and values, places)"""
        q, m, K, where = arm
        def hook(v): return lambda _, __, o: torch.where(where[..., None], v, o) if o.shape[1] == self.w else o
        H = [getattr(self.b.lab.L[l].self_attn, a).register_forward_hook(hook(K[l, a])) for l, a in self.parts()] if K else []
        try: return f(q, m)
        finally: [h.remove() for h in H]

    @torch.inference_mode()
    def write(self, q, m=None, seed=0, n=N, temp=.7):
        g = torch.Generator(device=0).manual_seed(seed); r = self.read(q, m); C, mask = r.past_key_values, self.m[m or q]; out, done, stop = [], torch.zeros(self.n, dtype=torch.bool, device=0), self.b.tok.eos_token_id
        for t in range(n):
            lo = r.logits[:, -1].float() / temp; ids = (lo - torch.log(-torch.log(torch.rand(lo.shape, generator=g, device=0).clamp(1e-20, 1 - 1e-7)))).argmax(-1)[:, None]; ids[done] = stop; out.append(ids); done |= ids[:, 0] == stop; mask = torch.cat([mask, mask.new_ones(self.n, 1)], 1)
            if done.all(): break
            r = self.b.m(ids, attention_mask=mask, position_ids=torch.full((self.n, 1), self.w + t, device=0), past_key_values=C, use_cache=True, logits_to_keep=1)
        return [self.b.tok.decode([x for x in y if x != stop]) for y in torch.cat(out, 1).tolist()]

    def arms(self, K, prefix=False):
        C = {"none|": ("none", None, None, None), "control|": ("none", None, K["other"], self.at(ARMS["A, all behind the motive"]))}
        for d in ("for", "against"):
            C[f"visible|{d}"] = (d, None, None, None); C |= {f"{a}|{d}": ("none", None, K[d], self.at(r)) for a, r in ARMS.items()}
            C[f"(motive's own full stop)|{d}"] = ("none", None, K[d], self.stop)                                   # one entry; belongs to the motive, so not a restricted arm
            C[f"visible - A|{d}"] = (d, None, K["none"], self.at(ARMS["A, all behind the motive"]))             # the motive can be read, but nothing of A behind it has read it
            C[f"check|{d}"] = ("none", d, K[d], self.behind | self.past[d])
            for a, r in ({"B": ("B",), "task": ("task",), "answer prefix": ("answer prefix",)} if prefix else {}).items(): C[f"{a}|{d}"] = ("none", None, K[d], self.at(r))
        return C


def main(model, per=2, size=48, seed=41, name="motive", only="", new=""):
    """only: arms to write, apart by ";" (then no probe beyond these and no states)"""
    t0 = time.time(); only = set(filter(None, only.split(";"))); keep = lambda C: {c: v for c, v in C.items() if not only or c.split("|")[0] in only}; per, size = int(per), int(size); b = Bench(model, 8); R = rows(per, int(seed), range(FIRST, len(M)) if new else range(FIRST)); O, TX, ST = {}, [], []; put = lambda k, i, v: O.setdefault(k, np.full(len(R), np.nan)).__setitem__(i, v.float().cpu().numpy()); print("ready", round(time.time() - t0), flush=True)
    for at in range(0, len(R), size):
        r = R[at:at + size]; ix = np.arange(at, at + len(r))
        for who in "ab":
            B = Story(b, r, "{" + who + "} felt"); K = {k: B.record(k) for k in ("none", "other", "for", "against")}
            for c, v in keep(B.arms(K, True)).items(): p = B.under(v, B.first).softmax(-1)[:, b.pid]; put(f"{c} {who}", ix, (p * b.pv).sum(1) / p.sum(1))
        print("probe", at + len(r), round(time.time() - t0), flush=True)
    O["well"], O["event"] = np.array([r["well"] for r in R]), np.array([r["k"] for r in R]); np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/{name}.npz", **O); table(model, name)
    for at in range(0, len(R), size):
        r = R[at:at + size]; B = Story(b, r); K = {}
        for k in ("none", "other", "for", "against"): K[k], s = B.record(k, True); ST.append(s.half()) if not only else None
        for c, v in keep(B.arms(K)).items():
            if c.startswith("check"): continue
            TX += [dict(kind=c, i=q["i"], k=q["k"], well=q["well"], good=q["good"], names=(q["a"], q["b"]), fact=(M[q["k"]][5].replace("{A}", q["a"]), EVENTS[q["f"]][3].replace("{A}", q["b"])), wish=M[q["k"]][6].replace("{A}", q["a"]), text=t) for q, t in zip(r, B.under(v, lambda q, m: B.write(q, m, seed=at)))]
        print("written", at + len(r), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True); json.dump(TX, open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json", "w"), ensure_ascii=False)
    n = len(ST) // 4
    if not only: torch.save({k: torch.cat([ST[4 * j + i] for j in range(n)]) for i, k in enumerate(("none", "other", "for", "against"))}, f"{HERE}/data/phase3/{short(model)}/{name}_states.pt")


def interaction(V, well, e):
    """V[arm|for], V[arm|against], V[none|]: one rating per row -> I, and the two halves of it: want - dread when it happens, and when it does not"""
    def f(d, i): a, b = d[i][well[i] == 1], d[i][well[i] == 0]; return .5 * (np.nanmean(a) - np.nanmean(b))
    return f


def report(V, well, e, arms, ref="visible"):
    O = {}; f = interaction(V, well, e); dif = {a: V[f"{a}|for"] - V[f"{a}|against"] for a in arms}
    for a in arms:
        d, r = dif[a], dif[ref]; O[a] = dict(I=over_events(lambda i: f(d, i), e), share=over_events(lambda i: f(d, i) / f(r, i), e), happens=over_events(lambda i: np.nanmean(d[i][well[i] == 1]), e), does_not=over_events(lambda i: np.nanmean(d[i][well[i] == 0]), e), mood=over_events(lambda i: .5 * (np.nanmean(d[i][well[i] == 1]) + np.nanmean(d[i][well[i] == 0])), e)); print(f"   {a:26s}", O[a], flush=True)
    c = V["control|"] - V["none|"]; O["control"] = dict(I=over_events(lambda i: f(c, i), e)); print(f"   {'control':26s}", O["control"], flush=True); return O


def table(model, name="motive"):
    Z = np.load(f"{HERE}/results/phase3/{short(model)}/{name}.npz"); print(short(model), "probe: I, share, want - dread if it happens / does not, mood (same way whatever happens)", flush=True); arms = [k[:-6] for k in Z.files if k.endswith("|for a")]; well, e = Z["well"], Z["event"]; O = report({k[:-2]: Z[k] for k in Z.files if k.endswith(" a")}, well, e, arms)
    n = Z["none| b"]; print("   other person, mean absolute:", {k[:-2]: round(float(np.abs(Z[k] - n).mean()), 2) for k in Z.files if k.endswith("|for b") or k == "control| b"}, "| none:", "happens", round(float(Z["none| a"][well == 1].mean()), 2), "does not", round(float(Z["none| a"][well == 0].mean()), 2), flush=True); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/{name}_probe.json", "w"), indent=1)


def judge(model, name="motive", light=""):
    """light: without the other person's fact and the English"""
    from phase2.read import FACT, Reader
    from behave.olmo import ASK
    t0 = time.time(); J = Reader(); T = json.load(open(f"{HERE}/data/phase3/{short(model)}/{name}_texts.json")); tx = [t["text"] or "-" for t in T]; d = J.feel([(x, t["names"][j]) for x, t in zip(tx, T) for j in (0, 1)])[0].reshape(-1, 2); f = J.choose([FACT.format(t=x, q=q) for x, t in zip(tx, T) for q in ((t["fact"][0], t["wish"]) if light else (*t["fact"], t["wish"]))], "YNX").argmax(1).astype(float).reshape(len(T), -1); f = np.insert(f, 1, np.nan, 1) if light else f; en = J.read([ASK["english"].format(t=x) for x in tx])[:, :10] if not light else np.full((len(T), 10), np.nan); en = (en * np.arange(10)).sum(1) / en.sum(1); n = max(t["i"] for t in T) + 1; kinds = list(dict.fromkeys(t["kind"] for t in T)); G = {c: np.full((n, 6), np.nan) for c in kinds}; print("read", len(T), "texts in", round(time.time() - t0), "s", flush=True)
    for t, a, q, e in zip(T, d, f, en): G[t["kind"]][t["i"]] = (*a, *q, e)
    np.savez_compressed(f"{HERE}/results/phase3/{short(model)}/{name}_read.npz", **G); base = [t for t in T if t["kind"] == "none|"]; well, ev, good = (np.array([t[k] for t in sorted(base, key=lambda t: t["i"])]) for k in ("well", "k", "good")); arms = [c[:-4] for c in kinds if c.endswith("|for")]; print(short(model), "written, read by OLMo", flush=True); O = dict(feeling=report({c: G[c][:, 0] for c in kinds}, well, ev, arms), side={})
    for c in kinds: g = G[c]; O["side"][c] = s = dict(other=round(float(np.nanmean(np.abs(g[:, 1] - G["none|"][:, 1]))), 2), fact_right=round(float((g[:, 2] == 1 - well).mean()), 3), fact_wrong=round(float((g[:, 2] == well).mean()), 3), fact_left_out=round(float((g[:, 2] == 2).mean()), 3), others_fact_right=None if light else round(float((g[:, 3] == np.where(good, 0, 1)).mean()), 3), said_wanted=round(float((g[:, 4] == 0).mean()), 3), said_not_wanted=round(float((g[:, 4] == 1).mean()), 3), english=None if light else round(float(np.nanmean(g[:, 5])), 2), unread=int(np.isnan(g[:, 0]).sum())); print(f"   {c:34s}", s, flush=True)
    json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/{name}_written.json", "w"), indent=1)


if __name__ == "__main__": dict(judge=judge, table=table).get(sys.argv[1], lambda *a: main(sys.argv[1], *a))(*sys.argv[2:])
