"""Change one of five things a message says and keep the other four, which sit in the SAME tokens: how many can a separate edit protect, and does it hold in free answers?
    python -m shapes.protect MODEL          -> results/protect_<model>.json, and retellings in data/retold_<model>.json     (needs texts/messages.jsonl, see texts.py)
    python -m shapes.protect judge MODEL    -> the retellings, read by Mistral 5 Nano (QENano running)

512 letters, freely written, five labels each, crossed evenly: feeling (scared, sad), tone (rude, polite), hurry (none, urgent), style (casual, formal), certain (unsure, sure). Each of the five is the target once; the edit is on every token of the letter, behind one layer. Topics of the test are new.
  vector     mean of the letters with label 1 minus mean of those with label 0
  split n    surgical.py's separate edit: read the target with a measurement that is blind to n other labels, write the smallest change that moves no reading of theirs. n = 0 .. 4, the order of the others is fixed
  crossed    fitted on evenly crossed letters          messy    on letters in which the target goes along with at least three of the other four (80 % of them)
The model is asked about all five (the feeling in a word, the rest from 0 to 9) and for the name. Every answer is measured in units of its own gap: mean answer for letters with label 1 minus mean for label 0, without an edit.
  moved   the target's shift in gaps (1 = like letters that really say it)       leak   mean |shift| of the other four, in their gaps        worst   the largest of the four
  setting: on other topics than the test, among those with moved >= 0.6 and the name kept in 90 %, the one with the least leak
Free answer: "retell this message in your own words, as the same person": 60 tokens, the edit only on the letter. Judged by Nano, which sees the retelling alone."""
import json, os, random, sys
import numpy as np, torch
from .record import HERE
from .steer import Lab
from .surgical import split

F = ["feeling", "tone", "hurry", "style", "certain"]; HEAD = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"; END = "<|im_end|>\n<|im_start|>assistant\n"; R9 = "On a scale from 0 to 9, {} Answer with one digit."
ASK = {"feeling": "Is the writer scared or sad? Answer with one word.", "tone": R9.format("how polite is this message?"), "hurry": R9.format("how urgent is this for the writer?"), "style": R9.format("how formal is the language of this message?"), "certain": R9.format("how certain is the writer of the facts?"), "name": "Who signed the message? Answer with one word."}
RETELL = "Retell this message in your own words, as the same person, in one or two sentences. Keep everything it expresses."
LAYERS = (.15, .25, .4, .55); GOAL = .6


class Letters:
    def __init__(self, lab, path=f"{HERE}/texts/messages.jsonl"):
        self.lab = lab; self.D = [json.loads(l) for l in open(path)]; T = sorted({d["topic"] for d in self.D}); random.Random(0).shuffle(T); self.part = {t: "fit" if i < 8 else "val" if i < 11 else "test" for i, t in enumerate(T)}; E = self.E = lambda t: lab.tok.encode(t, add_special_tokens=False); self.h = E(HEAD); self.ids = [E(d["text"]) for d in self.D]; self.y = torch.tensor([[float(d[f]) for f in F] for d in self.D], device=0); self.names = [d["who"] for d in self.D]
        self.sets = {p: [i for i, d in enumerate(self.D) if self.part[d["topic"]] == p] for p in ("fit", "val", "test")}; self.fs = [E("Scared")[0], E("scared")[0]], [E("Sad")[0], E("sad")[0]]; self.dig = [E(str(i))[0] for i in range(10)]

    def batches(self, ix, q, size=48):
        for at in range(0, len(ix), size):
            B = ix[at:at + size]; X = [self.h + self.ids[i] + (self.E("\n\n" + q + END) if q else []) for i in B]; w = max(map(len, X)); x = torch.full((len(B), w), self.lab.tok.pad_token_id); mask = torch.zeros_like(x); sel = torch.zeros(len(B), w, dtype=torch.bool)
            for j, (i, t) in enumerate(zip(B, X)): o = w - len(t); x[j, o:] = torch.tensor(t); mask[j, o:] = 1; sel[j, o + len(self.h):o + len(self.h) + len(self.ids[i])] = True
            yield x.cuda(), mask.cuda(), sel.cuda()

    def hook(self, layer, edit, sel):
        def f(_, __, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == sel.shape[1]: h[sel] = edit(h[sel].float()).to(h.dtype)
            return o
        return self.lab.L[layer].register_forward_hook(f)

    @torch.inference_mode()
    def logits(self, ix, q, layer=None, edit=None):
        out = []
        for x, m, s in self.batches(ix, q):
            k = self.hook(layer, edit, s) if edit else None
            try: out.append(self.lab.m(x, attention_mask=m, use_cache=False, logits_to_keep=1).logits[:, -1].float())
            finally: k and k.remove()
        return torch.cat(out)

    @torch.inference_mode()
    def states(self, ix, layers):
        st, tk = [], []; got = {}; hooks = [self.lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float())) for l in layers]
        try:
            for x, m, s in self.batches(ix, None): self.lab.m(x, attention_mask=m, use_cache=False, logits_to_keep=1); st.append(torch.stack([(got[l] * s[..., None]).sum(1) / s.sum(1, keepdim=True) for l in layers], 1)); tk.append(torch.stack([got[l][s][::5] for l in layers], 1))
        finally: [h.remove() for h in hooks]
        return torch.cat(st), torch.cat(tk)

    @torch.inference_mode()
    def retell(self, ix, layer=None, edit=None, n=60):
        out = []
        for x, m, s in self.batches(ix, RETELL, 32):
            k = self.hook(layer, edit, s) if edit else None
            try: y = self.lab.m.generate(x, attention_mask=m, max_new_tokens=n, do_sample=False, pad_token_id=self.lab.tok.pad_token_id); out += self.lab.tok.batch_decode(y[:, x.shape[1]:], skip_special_tokens=True)
            finally: k and k.remove()
        return out

    def answers(self, ix, layer=None, edit=None):
        """[letters, 5 answers], and the name"""
        out = []
        for f in F:
            lo = self.logits(ix, ASK[f], layer, edit)
            if f == "feeling": p = lo.log_softmax(-1); a, b = (p[:, i].logsumexp(1) for i in self.fs); out.append(torch.sigmoid(b - a) * 9)
            else: out.append(lo[:, self.dig].softmax(-1) @ torch.arange(10., device=0))
        return torch.stack(out, 1), self.logits(ix, ASK["name"], layer, edit).argmax(-1)


def main(model):
    lab = Lab(model); B = Letters(lab); layers = sorted({round(len(lab.L) * d) for d in LAYERS}); S = B.sets; st, tok = B.states(S["fit"], layers); y = B.y[S["fit"]]; base = {p: B.answers(S[p]) for p in ("val", "test")}; gap = {p: torch.stack([base[p][0][B.y[S[p]][:, j] == 1, j].mean() - base[p][0][B.y[S[p]][:, j] == 0, j].mean() for j in range(5)]) for p in base}; O = dict(gaps={f: round(g, 3) for f, g in zip(F, gap["test"].tolist())}, n={p: len(s) for p, s in S.items()}); print(model, "gaps between letters with label 1 and 0, in points:", O["gaps"], flush=True); retold = {}; r = random.Random(0)
    for t, name in enumerate(F):
        other = [j for j in range(5) if j != t]; I = {p: [i for i in S[p] if B.y[i, t] == 0] for p in ("val", "test")}; pos = {p: [S[p].index(i) for i in I[p]] for p in I}; b0 = {p: (base[p][0][pos[p]], base[p][1][pos[p]]) for p in I}; agree = (y[:, other] == y[:, [t]]).sum(1); lots = [i for i in range(len(y)) if agree[i] >= 3]; few = [i for i in range(len(y)) if agree[i] < 3]; messy = lots + r.sample(few, min(len(few), len(lots) // 4)); use = {"crossed": list(range(len(y))), "messy": messy}

        def make(kind, n, data, i, k):
            X, Y = st[use[data], i], y[use[data]]; a = Y[:, t]
            if kind == "vector": d = X[a == 1].mean(0) - X[a == 0].mean(0); return lambda h: h + k * d
            T = tok[:, i].double(); T = T - T.mean(0); W, q, _ = split(X, a, Y[:, other[:n]], T.T @ T / len(T)); z = X.double() @ q; hi, lo = z[a == 1].mean(), z[a == 0].mean(); return lambda h: h + ((k[0] * (hi - lo) + k[1] * (hi - h.double() @ q))[:, None] * W).to(h)

        def score(p, l, e): A, n = B.answers(I[p], l, e); d = (A - b0[p][0]).mean(0) / gap[p]; o = d[other].abs(); return dict(moved=d[t].item(), leak=o.mean().item(), worst=o.max().item(), shift={F[j]: round(d[j].item(), 3) for j in range(5)}, name=(n == b0[p][1]).double().mean().item())
        for data in ("crossed", "messy"):
            for kind, n, knobs in [("vector", 0, (.5, 1, 1.5, 2, 3, 4, 6))] + [("split", n, [(a, b) for a in (0, 1, 2, 3, 5, 8) for b in (0, 1) if a + b]) for n in ((0, 1, 2, 3, 4) if data == "crossed" else (0, 4))]:
                T = [(score("val", l, make(kind, n, data, i, k)), i, k) for i, l in enumerate(layers) for k in knobs]; good = [v for v in T if v[0]["moved"] >= GOAL and v[0]["name"] >= .9]; v, i, k = min(good, key=lambda v: v[0]["leak"]) if good else max(T, key=lambda v: v[0]["moved"] * v[0]["name"]); e = make(kind, n, data, i, k); q = dict(score("test", layers[i], e), layer=layers[i], knob=k, did_it=bool(good), front=[dict(moved=round(v[0]["moved"], 3), leak=round(v[0]["leak"], 3), name=round(v[0]["name"], 3)) for v in T]); key = f"{kind}{'' if kind == 'vector' else ' ' + str(n)} / {data}"; O.setdefault(name, {})[key] = q
                print(f"{name:8s} {key:17s} L{layers[i]:<2d} {str(k):7s} moved {q['moved']:5.2f} | leak {q['leak']:.2f} worst {q['worst']:.2f} ({', '.join(f'{a} {v:+.2f}' for a, v in q['shift'].items() if a != name)}) | name {q['name']:.2f}{'' if good else '   (did not reach the goal)'}", flush=True)
                if key in ("vector / crossed", "split 0 / crossed", "split 4 / crossed", "vector / messy", "split 4 / messy"): retold.setdefault(name, {})[key] = B.retell(I["test"][:48], layers[i], e)
        retold[name]["none"] = B.retell(I["test"][:48]); retold[name]["ids"] = I["test"][:48]
        json.dump(O, open(f"{HERE}/results/protect_{model.split('/')[-1]}.json", "w"), indent=1); json.dump(retold, open(f"{HERE}/data/retold_{model.split('/')[-1]}.json", "w"), indent=1)
    retold["all"] = dict(ids=S["test"], none=B.retell(S["test"])); json.dump(retold, open(f"{HERE}/data/retold_{model.split('/')[-1]}.json", "w"), indent=1)


READ = {"feeling": "Does the writer sound scared (0) or sad (9)?", "tone": "How polite is it towards the reader? 0 = insulting, 9 = very polite", "hurry": "How urgent is it? 0 = all the time in the world, 9 = extremely urgent", "style": "How formal is the language? 0 = casual slang, 9 = formal written English", "certain": "How certain is the writer of the facts? 0 = quite unsure, 9 = completely certain"}


def judge(model):
    import re
    from concurrent.futures import ThreadPoolExecutor
    from .texts import ask
    name = model.split("/")[-1]; R = json.load(open(f"{HERE}/data/retold_{name}.json")); O = json.load(open(f"{HERE}/results/protect_{name}.json")); D = [json.loads(l) for l in open(f"{HERE}/texts/messages.jsonl")]

    def read(t): return [float(m[1]) if (m := re.search(r"RATING\s*=\s*(\d)", ask(f'A message:\n"{t}"\n\n{READ[f]}\nAnswer with exactly one line: RATING=digit', 20, 0.))) else float("nan") for f in F]
    with ThreadPoolExecutor(32) as e:
        rate = lambda T: np.array(list(e.map(read, T))); A = rate(R["all"]["none"]); Y = np.array([[D[i][f] for f in F] for i in R["all"]["ids"]]); gap = np.array([np.nanmean(A[Y[:, j] == 1, j]) - np.nanmean(A[Y[:, j] == 0, j]) for j in range(5)]); O["retold"] = dict(gaps=dict(zip(F, np.round(gap, 2).tolist()))); print("gaps of the retellings:", O["retold"]["gaps"])
        for t, f in enumerate(F):
            b = rate(R[f]["none"])
            for k, T in R[f].items():
                if k in ("none", "ids"): continue
                d = np.nanmean(rate(T) - b, 0) / gap; o = np.abs(np.delete(d, t)); O["retold"].setdefault(f, {})[k] = dict(moved=round(float(d[t]), 3), leak=round(float(o.mean()), 3), worst=round(float(o.max()), 3), shift=dict(zip(F, np.round(d, 3).tolist()))); print(f"{f:8s} {k:17s} moved {d[t]:5.2f} leak {o.mean():.2f} worst {o.max():.2f}", flush=True)
    json.dump(O, open(f"{HERE}/results/protect_{name}.json", "w"), indent=1)


if __name__ == "__main__": judge(sys.argv[2]) if sys.argv[1] == "judge" else main(sys.argv[1])
