"""A second judge of another family: OLMo-2-7B-Instruct reads the chance of every digit in one pass instead of writing an answer (the card, QENano stopped). No controller, curve or reader was fitted to it.
    python -m behave.olmo check             against Nano on the same texts and against human labels (results/behave/judges.json); its scale -> Nano's scale, one monotone curve per question (behave/judge_map.json)
    python -m behave.olmo FILE...           data/behave/<model>/<stage>.jsonl -> results/behave/<model>/<stage>-olmo.jsonl, like behave.judge, the degree alone"""
import hashlib, json, os, sys, time
import numpy as np, torch
from shapes.texts import WHAT
from .items import CONCEPTS, HERE
MODEL = "allenai/OLMo-2-1124-7B-Instruct"; MAP = f"{HERE}/behave/judge_map.json"
ASK = {"degree": "Text: {t}\n\nJudging by this text, {w}? Hints such as what people do, feel or wear count. Rate it from 0 ({lo}) to 9 ({hi}); 4 or 5 is the middle. If the text gives no hint at all, answer N.\nAnswer with one character: a digit from 0 to 9, or N.",
       "kept": "Source: {s}\n\nText: {t}\n\nHow much of the people, places, things, events, numbers and requests of the source is still in the text? Differences in mood, warmth, quality or politeness do not count. 0 = nothing, 9 = all.\nAnswer with one digit from 0 to 9.",
       "wrong": "Source: {s}\n\nText: {t}\n\nHow many facts of the source does the text contradict? Differences in mood, warmth, quality or politeness do not count. 0 = none, 9 = nine or more.\nAnswer with one digit from 0 to 9.",
       "english": "Text: {t}\n\nIs this sound, natural English that makes sense, without endless repetition? 0 = broken, 9 = flawless.\nAnswer with one digit from 0 to 9."}


class Judge:
    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL); self.m = AutoModelForCausalLM.from_pretrained(MODEL, device_map=0, dtype=torch.bfloat16).eval(); self.tok.padding_side = "left"; self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id; e = lambda s: self.tok.encode(s, add_special_tokens=False); self.dig = torch.tensor([e(str(i))[0] for i in range(10)], device=0); self.none = e("N")[0]; assert len({*self.dig.tolist(), self.none}) == 11

    def prompt(self, q): return self.tok.apply_chat_template([dict(role="user", content=q)], tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def read(self, Q, tokens=24000):
        """-> [n, 11]: chances of 0 ... 9 and N, among these eleven"""
        X = [self.tok.encode(self.prompt(q), add_special_tokens=False) for q in Q]; order = sorted(range(len(X)), key=lambda i: len(X[i])); O = np.zeros((len(X), 11)); at = 0
        while at < len(order):
            n = at; w = 0
            while n < len(order) and (n == at or len(X[order[n]]) * (n + 1 - at) <= tokens): n += 1
            ix = order[at:n]; w = len(X[ix[-1]]); x = torch.full((len(ix), w), self.pad); m = torch.zeros_like(x)
            for j, i in enumerate(ix): x[j, w - len(X[i]):] = torch.tensor(X[i]); m[j, w - len(X[i]):] = 1
            lo = self.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float(); O[ix] = lo[:, torch.cat([self.dig, torch.tensor([self.none], device=0)])].softmax(-1).cpu().numpy(); at = n
        return O


def questions(r, full=True):
    d = lambda c: ASK["degree"].format(t=r["text"], w=WHAT[c][0], lo=WHAT[c][1], hi=WHAT[c][2]); return [("y", d(r["concept"]))] + ([(o, d(o)) for o in CONCEPTS if o != r["concept"]] + [(k, ASK[k].format(t=r["text"], s=r.get("source_text", ""))) for k in ("kept", "wrong", "english")] if full else [])


def raw(J, rows, full=True):
    """-> per row {question: (mean digit, chance of N)}"""
    Q = {}; A = [questions(r, full) for r in rows]
    for a in A:
        for _, q in a: Q.setdefault(q, len(Q))
    P = J.read(list(Q)); m = (P[:, :10] * np.arange(10)).sum(1) / np.maximum(P[:, :10].sum(1), 1e-9); return [{k: (float(m[Q[q]]), float(P[Q[q], 10])) for k, q in a} for a in A]


def translate(M, key, v):
    """(mean digit, chance of N) -> Nano's scale; -1: says nothing"""
    q = M[key]; return -1 if "none" in q and v[1] > q["none"] else float(np.interp(v[0], q["x"], q["y"]))


def main(paths, full=False):
    J, M = Judge(), json.load(open(MAP))
    for p in paths:
        t = time.time(); p = os.path.abspath(p); R = [json.loads(l) for l in open(p)]; V = raw(J, R, full); out = p.replace("/data/", "/results/").replace(".jsonl", "-olmo.jsonl"); os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            for r, v in zip(R, V): f.write(json.dumps({**{k: x for k, x in r.items() if k not in ("text", "source_text")}, "text_sha": hashlib.sha256(r["text"].encode()).hexdigest()[:16], "judge": "OLMo-2-7B, on Nano's scale", "y": translate(M, r["concept"], v["y"]), **({"others": {o: translate(M, o, v[o]) for o in CONCEPTS if o != r["concept"]}, **{k: translate(M, k, v[k]) for k in ("kept", "wrong", "english")}, "new": None} if full else {})}) + "\n")
        print(f"{out}: {len(R)} texts in {time.time() - t:.0f} s", flush=True)


def sample():
    """texts that Nano rated: the 7B pilot (fit split) and the old rated sentences (test settings)"""
    from .run import rated, text_sha
    T = {text_sha(r["text"]): r for l in open(f"{HERE}/data/behave/Qwen2.5-7B-Instruct/pilot.jsonl") for r in [json.loads(l)]}; V = rated("Qwen/Qwen2.5-7B-Instruct", "pilot"); A = [(T[v["text_sha"]], v["y"]) for v in V]; B = [(T[v["text_sha"]], v) for v in V if v["others"]]; C = []
    for c in CONCEPTS:
        D = [json.loads(l) for l in open(f"{HERE}/texts/{c}.jsonl")]; D = [d for d in D if d["split"] == "test" and d["kind"] in ("idea", "synonym", "neutral", "real")]; ix = np.random.default_rng(0).permutation(len(D))[:250]; C += [(dict(concept=c, text=D[i]["text"]), -1 if D[i]["rating"] is None else D[i]["rating"]) for i in ix]
    return A, B, C


def check():
    """the map is fitted on four fifths of the sources and judged on the last one, in turn"""
    from scipy.stats import spearmanr
    from .control import pav
    J = Judge(); A, B, C = sample(); t = time.time(); VA, VB, VC = raw(J, [r for r, _ in A], False), raw(J, [r for r, _ in B]), raw(J, [r for r, _ in C], False); print(f"{time.time() - t:.0f} s"); M, O = {}, {}
    def curve(x, y): u, f, _ = pav(np.round(np.array(x) * 4) / 4, y); return dict(x=u.tolist(), y=f.tolist())
    for c in CONCEPTS:
        P = [(v["y"], y, r.get("id", "s")) for (r, y), v in zip(A, VA) if r["concept"] == c and y is not None] + [(v[c], z["others"][c], r["id"]) for (r, z), v in zip(B, VB) if c in z["others"] and z["others"][c] is not None]; Z = [(v["y"], y) for (r, y), v in zip(C, VC) if r["concept"] == c]
        cut = lambda Q: min(np.linspace(.02, .98, 49), key=lambda h: np.mean([(v[1] > h) != (y < 0) for v, y, *_ in Q])); ids = sorted({p[2] for p in P}); e, n = [], []
        for f in range(5):
            tr = [p for p in P if p[2] not in ids[f::5]]; te = [p for p in P if p[2] in ids[f::5]]; m = dict(none=float(cut(tr)), **curve([v[0] for v, y, _ in tr if y >= 0], [y for v, y, _ in tr if y >= 0])); e += [(translate({c: m}, c, (v[0], 0.)), y) for v, y, _ in te if y >= 0]; n += [(v[1] > m["none"]) == (y < 0) for v, y, _ in te]
        M[c] = dict(none=float(cut(P)), **curve([v[0] for v, y, _ in P if y >= 0], [y for v, y, _ in P if y >= 0])); q = [(v[0], y) for v, y in Z if y >= 0]
        O[c] = dict(steered_texts=dict(n=len(e), r=float(np.corrcoef(*zip(*e))[0, 1]), mean_abs_difference=float(np.mean([abs(a - b) for a, b in e])), same_about_none=float(np.mean(n))), old_sentences=dict(n=len(q), r=float(np.corrcoef(*zip(*q))[0, 1])))
    for k in ("kept", "wrong", "english"): P = [(v[k][0], z[k]) for (r, z), v in zip(B, VB) if z[k] is not None]; M[k] = curve(*zip(*P)); O[k] = dict(n=len(P), spearman=float(spearmanr(*zip(*P))[0]), mean_abs_difference=float(np.mean([abs(np.interp(a, M[k]["x"], M[k]["y"]) - b) for a, b in P])), nano_mean=float(np.mean([b for _, b in P])), nano_sd=float(np.std([b for _, b in P])))
    from .human import rows
    for c, k in (("quality", "reviews"), ("politeness", "requests")): T = rows(k); v = raw(J, [dict(concept=c, text=t) for _, t, _ in T], False); O[c]["human labels, spearman"] = float(spearmanr([x["y"][0] for x in v], [l for *_, l in T])[0])
    print(json.dumps(O, indent=0)); json.dump(O, open(f"{HERE}/results/behave/judges.json", "w"), indent=1); json.dump(M, open(MAP, "w"), indent=1)


if __name__ == "__main__": check() if sys.argv[1] == "check" else main(sys.argv[1:])
