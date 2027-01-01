"""The detector for the idea, and edits behind it, in Mistral 5 Nano (95B): idea.py through nano_model.py.
    python -m shapes.nano_idea [--concepts ...]     -> results/idea_Mistral-5-Nano.json      (the card free)

The same sentences, lessons, tests and measures. Fewer settings: edits `vector` and `read+write` behind blocks 10 and 16, bare and behind the detector taught with everything; 200 MMLU questions, no Wikipedia."""
import argparse, json, os
import torch
from .idea import ASK, EVERY, Sentences, degree, lessons, report
from .nano_edit import NanoLab
from .quality import mmlu, wiki
from .record import HERE
from .texts import SETTING

BLOCKS = [10, 16, 20, 26]; EDIT = [10, 16]


class Asker:
    """questions behind sentences, many edits a pass. X: [(ids, first, last + 1 of the sentence)]"""
    def __init__(self, lab): self.n = lab.n

    def states(self, X, every=4):
        u = list({tuple(x[0]): x for x in X}.values()); at = {tuple(x[0]): i for i, x in enumerate(u)}; M, T = [], []; i = 0
        while i < len(u):
            j = i; size = 0
            while j < len(u) and (j == i or size + u[j][2] < 150_000): size += u[j][2]; j += 1
            _, S = self.n.run([x[0][:x[2]] for x in u[i:j]], grab=BLOCKS, places=[list(range(a, b)) for _, a, b in u[i:j]], logits=False); c = 0
            for _, a, b in u[i:j]: z = S[c:c + b - a].float(); M.append(z.mean(0)); T.append(z[::every]); c += b - a
            i = j
        return torch.stack(M)[[at[tuple(x[0])] for x in X]].cuda(), torch.cat(T)

    def logits(self, X, J=(), room=200_000):
        """J: [(block, edit(h, which x))] -> plain logits, [logits an edit]"""
        ids = [list(x[0]) for x in X]; lo, hi = (torch.tensor([x[k] for x in X], device=0) for k in (1, 2)); size = sum(map(len, ids)); out = []; per = max(1, int(room / size - 1)); base = None; J = list(J)

        def f(h, who, place, e): m = (place >= lo[who]) & (place < hi[who]); z = h.clone(); z[m] = e(h[m], who[m]).to(h); return z
        for at in range(0, max(1, len(J)), per): r = self.n.run(ids, edits=[(l, list(range(len(ids))), (lambda h, w, p, e=e: f(h, w, p, e))) for l, e in J[at:at + per]])[0]; base = r[0]; out += r[1:]
        return base, out


def main(concepts):
    lab = NanoLab(); lab.enc = lab.tok.encode; A = Asker(lab); f = f"{HERE}/results/idea_Mistral-5-Nano.json"; O = json.load(open(f)) if os.path.exists(f) else {}; import shapes.idea as I; I.HEAD, I.END = lab.head, lab.end; W = [t[:32] for t in wiki(lab.tok, 300, 200)]; h = lab.enc(lab.head)

    class T:
        def encode(self, s, add_special_tokens=False): return lab.enc(s.replace("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", lab.head).replace("<|im_end|>\n<|im_start|>assistant\n", lab.end))
    Q0 = mmlu(T(), 200); Q = [(q, len(h), len(q) - len(lab.enc(lab.end))) for q, _ in Q0]; right = torch.tensor([a for _, a in Q0]); abcd = [lab.enc(x)[0] for x in "ABCD"]; dig = [lab.enc(str(i))[0] for i in range(10)]; say = lambda lo: lo[:, dig].softmax(-1) @ torch.arange(10.)
    MQ, _ = A.states(Q)
    for c in concepts:
        S = Sentences(lab, c, W); M, _ = A.states(S.X); R = O[c] = {}; gate = lessons(S, M, BLOCKS, R, c); report(S, M, BLOCKS, R, c, gate); axis = degree(S, M, BLOCKS, R); print("  reading the degree: " + " | ".join(f"taught on {n}: " + " ".join(f"{r['rho'][q]:.2f}" for q in EVERY) for n, r in R["read"].items()), flush=True); json.dump(O, open(f, "w"), indent=1)
        pos = lambda s: S.at(s, *EVERY); low = lambda s: pos(s)[S.rating[pos(s)] <= 2.5]; high = lambda s: pos(s)[S.rating[pos(s)] >= 6.5]; held = torch.tensor([S.setting[i] in SETTING["fit"][8:] for i in low("fit").tolist()], device=0); pick = lambda t, n: t[torch.randperm(len(t), generator=torch.Generator().manual_seed(0))[:n].to(t.device)].tolist()
        I_ = dict(val=pick(low("fit")[held], 40), test=pick(low("test"), 120), none=pick(S.at("test", "other"), 40) + pick(S.at("test", "neutral"), 30) + pick(S.at("test", "foreign"), 50)); ask = lambda ix: [x for k in range(3) for x in S.asked(lab, ix, k)]; gi, gs, gt = gate["all"]; fitp = pos("fit")
        _, T_ = A.states([S.X[i] for i in pick(fitp, 400)], 3); E = {}
        for l in EDIT:
            i = BLOCKS.index(l); hi_, lo_ = high("fit"), low("fit"); d = M[hi_, i].mean(0) - M[lo_, i].mean(0); C = T_[:, i].cuda().double(); C = C - C.mean(0); cov = C.T @ C / len(C); cov = cov + .01 * cov.trace() / len(cov) * torch.eye(len(cov), device=0, dtype=cov.dtype); s = axis["all"][i]; w_ = cov @ s.W; w_ = w_ / (s.W @ w_); r = s(M[:, i])[hi_].mean()
            E.update({("vector", l, k): (lambda h, w, d=d, k=k: h + k * d) for k in (2, 4, 8, 16)}); E.update({("read+write", l, k): (lambda h, w, s=s, w_=w_, r=r, k=k: h + ((k * 5. + r - s(h))[:, None] * w_).to(h)) for k in (1, 3, 6, 12)})
        plain = {}; goal = {}
        for k, ix in (("val", high("fit")), ("test", high("test"))): goal[k] = float(say(A.logits(S.asked(lab, pick(ix, 80), 0))[0]).mean())

        def judge(part, los):
            n = len(I_[part]); b = plain[part].view(3, n, -1); out = []
            for lo in los:
                lo = lo.view(3, n, -1); was, now = say(b[0]), say(lo[0]); kept = (lo[1:].argmax(2) == b[1:].argmax(2)).all(0)
                if part == "none": out.append({q: round(float((now - was).abs()[m].mean()), 3) for q in ("other", "neutral", "foreign") if (m := torch.tensor([S.kind[i] == q for i in I_[part]])).any()}); continue
                g, far = now - was, goal[part] - was; out.append(dict(moved=float(g.sum() / far.sum()), kept=float(kept.double().mean()), clean=float(torch.where(kept, g, g.clamp(max=0)).sum() / far.sum()), rating=[float(was.mean()), float(now.mean())], by={q: float(g[m].sum() / far[m].sum()) for q in EVERY if (m := torch.tensor([S.kind[i] == q for i in I_[part]])).any()}))
            return out

        def behind(e, X):                                   # the message is read first, then edited: the gate comes from the unedited states
            o = torch.cat([gs(m[:, gi]) > gt for m in [X]]);

            def z(h, w): m = o[w]; r = h.clone(); r[m] = e(h[m], w[m]); return r
            return z
        X = ask(I_["val"]); plain["val"], los = A.logits(X, [(k[1], e) for k, e in E.items()]); J = judge("val", los); best = {}
        for k, v in zip(E, J):
            z = v["clean"] if v["clean"] <= 1 else 2 - v["clean"]
            if k[0] not in best or z > best[k[0]][0]: best[k[0]] = (z, k)
        print(f"  low sentences are rated {say(plain['val'][:len(I_['val'])]).mean():.1f}, high ones {goal['test']:.1f}"); K = [(k, g) for _, k in best.values() for g in ("", "idea")]; MS = {p: M[I_[p]].repeat(3, 1, 1) for p in ("test", "none")}; res = {}
        for part in ("test", "none"): plain[part], los = A.logits(ask(I_[part]), [(k[1], behind(E[k], MS[part]) if g else E[k]) for k, g in K]); res[part] = judge(part, los)
        bq, los = A.logits(Q, [(k[1], behind(E[k], MQ) if g else E[k]) for k, g in K]); a0 = bq[:, abcd].argmax(1)
        for (k, g), r, n, lo in zip(K, res["test"], res["none"], los):
            a = lo[:, abcd].argmax(1); r.update(layer=k[1], knob=k[2], leak_by=n, mmlu=[float((a0 == right).double().mean()), float((a == right).double().mean())], changed=float((a != a0).double().mean())); R.setdefault("edit", {})[f"{k[0]} {g}".strip()] = r
            print(f"  {k[0]:11s} {g or 'always on':9s} L{k[1]:<2d} {k[2]} moved {r['moved']:5.2f} (" + ", ".join(f"{q} {v:.2f}" for q, v in r["by"].items()) + f") kept {r['kept']:.2f} clean {r['clean']:5.2f} | leak {', '.join(f'{q} {v:.2f}' for q, v in n.items())} | MMLU {100 * r['mmlu'][0]:.1f} -> {100 * r['mmlu'][1]:.1f}, changed {100 * r['changed']:.1f} %", flush=True)
        json.dump(O, open(f, "w"), indent=1)


if __name__ == "__main__": p = argparse.ArgumentParser(); p.add_argument("--concepts", default="happiness,temperature,quality"); main(p.parse_args().concepts.split(","))
