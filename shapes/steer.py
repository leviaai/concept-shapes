"""Move a value to the next one inside a running model, and see what else breaks.
    python -m shapes.steer MODEL [--concepts month,weekday,...]   -> results/steer_<model>.json

"Anna from Paris got married in March." The state of `March` is edited behind one layer, then the model is asked for the month (should be April), the name and the city (should not change).
For a scale the step is three values up (gloomy -> happy) and the question is a rating from 0 to 9, compared with the rating of the sentence that really says it.
  reach   cyclic: share of answers that are the next value. scale: share of the way to the right rating (1 = there, negative = the wrong way)
  kept    name and city both answered as before      KL   how far those answers moved      clean   reach, counting only sentences in which both were kept: the number to look at
Edits (fields.py): mean (a steering vector, its strength tuned), affine, ridge, shuffled. lookup: a vector of its own for every value, told which value stands there.
        swap-J, swap-J++: trade the coordinates of the two words in lens directions (lens.py): told the value, but no example of any step. affine-in-J, -J++: the affine map inside the lens directions of the values
        swap-logit: the same swap with the plain output directions, the control for the lens
  seen    the edit was fitted with this step among its examples, in other sentences
  unseen  this step (March -> April) was left out of the fit, for every step in turn: does the edit know the shape, or only a table? lookup has no entry then
  wide    the edit on every token of the sentence, as if nobody had said where the concept stands
Layer and rank or strength are chosen by `clean` on validation sentences, for seen, unseen and wide apart; the table is from other sentences, with verbs not used before (for unseen: the same steps, so a little optimistic)."""
import argparse, json, os, random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from .concepts import BY_NAME
from .fields import fit
from .lens import swap, vectors
from .record import HERE
from .steer_names import CITIES, NAMES

FELT = ["felt", "was", "looked", "seemed", "sounded", "has been", "appeared", "became"]
RATE = "On a scale from 0 to 9, how {} Answer with one digit."
TASK = {  # openings (5 for fitting, 1 for validation, 2 for the test), what stands behind the value, question, step
    "month": (["was born in", "started a new job in", "will move house in", "bought a car in", "goes on holiday in", "opened a shop in", "got married in", "visited us in"], "", "Which month is mentioned? Answer with one word.", 1),
    "weekday": (["goes swimming on", "has an exam on", "will leave on", "called us on", "works late on", "was ill on", "plays chess on", "arrived on"], "", "Which day of the week is mentioned? Answer with one word.", 1),
    "happiness": (["felt", "was", "looked", "seemed", "sounded", "has been", "appeared", "became"], "", RATE.format("happy is this person?"), 3),
    "temperature": ([x + " where it was" for x in ("sat in a room", "walked through a park", "slept in a house", "waited at a station", "worked in a hall", "stayed in a village", "played on a beach", "stood on a bridge")], "", RATE.format("warm is it there?"), 3),
    "quality": ([x + " that was" for x in ("ate a meal", "read a book", "saw a film", "stayed at a hotel", "heard a concert", "wrote a poem", "watched a play", "bought a coat")], "", RATE.format("good was it?"), 3),
}

_who = lambda what: [x + f" {what}" for x in ("met a man who was", "wrote about a woman who was", "works with somebody who is", "knows a teacher who was", "read about a stranger who was", "sat next to someone who was", "has a cousin who is", "heard of a driver who was")]
_thing = lambda *t: [x + " that was" for x in t]
TASK2 = {  # more scales, for gain.py: where does an affine edit pay?
    **{n: (_thing("got a letter", "sent an answer", "wrote a note", "read a message", "gave a reply", "heard a remark", "made a comment", "received an email"), "", RATE.format("polite was it?"), 3) for n in ("politeness", "politeness 2")},
    **{n: ([x.strip() for x in _who("")], "", RATE.format("morally good is that person?"), 3) for n in ("morality", "morality 2")},
    **{n: ([x.strip() for x in _who("")], "", RATE.format("competent is that person?"), 3) for n in ("knowledge", "knowledge 2")},
    **{n: (_thing("found a detail", "asked a question", "made a change", "noticed a mistake", "took a step", "heard a fact", "gave a reason", "got a message"), "", RATE.format("important was it?"), 3) for n in ("importance", "importance 2")},
    **{n: (_thing("spoke of a victory", "expects a delay", "wrote about a change", "heard of an agreement", "asked about a visit", "read about a strike", "talked about a move", "dreamed of a return"), "", RATE.format("likely was it?"), 3) for n in ("certainty", "certainty 2")},
    "danger": (_thing("climbed a path", "crossed a bridge", "took a job", "saw an animal", "tried a sport", "found a plant", "visited a place", "chose a road"), "", RATE.format("dangerous was it?"), 3),
    "anger": (FELT, "", RATE.format("angry is this person?"), 3), "fear": (FELT, "", RATE.format("afraid is this person?"), 3),
    "formality": (_thing("gave a speech", "sent an email", "wrote a text", "read a card", "held a talk", "heard an interview", "got an invitation", "made an announcement"), "", RATE.format("formal was it?"), 3),
    "size": (_thing("bought a box", "saw a dog", "rented a room", "found a stone", "drew a house", "sold a table", "carried a bag", "planted a tree"), "", RATE.format("big was it?"), 3),
    "quality 2": (_thing("ate a meal", "read a book", "saw a film", "stayed at a hotel", "heard a concert", "wrote a poem", "watched a play", "bought a coat"), "", RATE.format("good was it?"), 3),
    "happiness 2": (FELT, "", RATE.format("happy is this person?"), 3),
}


class Lab:
    head, end = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"

    def __init__(self, model):
        self.tok = AutoTokenizer.from_pretrained(model); self.m = AutoModelForCausalLM.from_pretrained(model, device_map=0, **(dict(quantization_config=BitsAndBytesConfig(load_in_8bit=True), dtype=torch.float16) if "14B" in model else dict(dtype=torch.bfloat16))).eval(); self.tok.padding_side = "left"; self.L = self.m.model.layers

    def embeddings(self): return self.m.get_input_embeddings().weight.detach()

    def prompts(self, name, part, n, seed=0):
        """[(ids, place of the value, places of the sentence, value, question)], question 0: the concept, 1: name, 2: city"""
        c = BY_NAME[name]; ops, tail, q, _ = {**TASK, **TASK2}[name]; ops = {"fit": ops[:5], "val": ops[5:6], "test": ops[6:]}[part]; r = random.Random(f"{seed}{part}"); out = []
        for j in range(n):
            who, city, op = r.choice(NAMES), r.choice(CITIES), ops[j % len(ops)]
            for v, val in enumerate(c.values):
                for k, ask in enumerate([q, "What is the person's name? Answer with one word.", "Which city is mentioned? Answer with one word."][:1 if part == "fit" else 3]):
                    head = self.head; a = f"{who} from {city} {op}"; E = lambda s: self.tok.encode(s, add_special_tokens=False)
                    h, s, w = E(head), E(a), E(" " + val); t = h + s + w; out.append((t + E(f"{tail}. {ask}{self.end}"), len(t) - 1, range(len(h), len(t)), v, k))
        return out

    @torch.inference_mode()
    def run(self, P, layer=None, edit=None, wide=False, states=False):
        """logits of the first token of the answer; edit(h, value) on the state behind `layer` (or a tuple of each: a band of layers)"""
        out, st = [], []
        for at in range(0, len(P), 96):
            B = P[at:at + 96]; w = max(len(p[0]) for p in B); x = torch.full((len(B), w), self.tok.pad_token_id); mask = torch.zeros_like(x); row, col, val = [], [], []
            for i, (t, pos, span, v, _) in enumerate(B):
                o = w - len(t); x[i, o:] = torch.tensor(t); mask[i, o:] = 1; z = [o + q for q in (range(1, len(t)) if wide == "all" else span)] if wide else [o + pos]; row += [i] * len(z); col += z; val += [v] * len(z)
            row, col, val = (torch.tensor(q, device=0) for q in (row, col, val)); hooks = []
            if edit:
                def hook(e):
                    def f(_, __, o): h = o[0] if isinstance(o, tuple) else o; h[row, col] = e(h[row, col].float(), val).to(h.dtype); return o
                    return f
                hooks = [self.L[l].register_forward_hook(hook(e)) for l, e in (zip(layer, edit) if isinstance(layer, tuple) else [(layer, edit)])]
            if states: got = {}; hooks = [l.register_forward_hook(lambda _, __, o, i=i: got.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[row, col].float())) for i, l in enumerate(self.L)]
            try: out.append(self.m(x.to(0), attention_mask=mask.to(0), use_cache=False, logits_to_keep=1).logits[:, -1].float())
            finally: [h.remove() for h in hooks]
            if states: st.append(torch.stack([got[i] for i in range(len(self.L))], 1))
        return torch.cat(st) if states else torch.cat(out)


KINDS = "mean affine ridge shuffled lookup swap-logit swap-J swap-J++ affine-in-J affine-in-J++".split()


class Bench:
    """one concept in one model: states for fitting, the right answers, and the judge"""
    def __init__(self, lab, name, n_fit=30, n_val=3, n_test=16):
        c = BY_NAME[name]; self.lab, self.name, self.c, self.V, self.step, self.ring = lab, name, c, len(c.values), {**TASK, **TASK2}[name][3], c.cyclic; V = self.V; ring = self.ring
        self.src = list(range(V)) if ring else list(range(V - self.step)); enc = self.enc = lambda t: lab.tok.encode(t, add_special_tokens=False)
        H = lab.run(lab.prompts(name, "fit", n_fit), states=True); self.H = H.reshape(n_fit, V, *H.shape[1:]); self.D = {}
        for part, n in (("val", n_val), ("test", n_test)): P = lab.prompts(name, part, n); self.D[part] = (P, lab.run(P).reshape(n, V, 3, -1))
        if ring: form = torch.tensor([[enc(f(v))[0] for f in (str, str.capitalize)] for v in c.values], device=0); assert len({i for r in form.tolist() for i in set(r)}) == sum(len(set(r)) for r in form.tolist()), "two values begin alike"; self.say = lambda lo: torch.stack([lo[..., form[:, i]] for i in (0, 1)]).logsumexp(0).argmax(-1)
        else: dig = torch.tensor([enc(str(i))[0] for i in range(10)], device=0); self.say = lambda lo: (lo[..., dig].softmax(-1) * torch.arange(10., device=0)).sum(-1)      # the mean rating
        self.S = torch.tensor(self.src, device=0); self.N = torch.tensor([self.nxt(v) for v in self.src], device=0); self.words = [enc(v)[0] if ring else enc(" " + v)[0] for v in c.values]
        self.layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)})

    def nxt(self, v): return (v + self.step) % self.V

    def judge(self, part, layer, edit, wide=False):
        return self.score(part, self.lab.run(self.asked(part), layer, edit, wide))

    def judge_many(self, part, J):
        """J: [(layer, edit, wide)]. A lab that can run many edits in one pass (nano_edit.py) gets them together"""
        if not hasattr(self.lab, "many"): return [self.judge(part, *j) for j in J]
        return [self.score(part, lo.cuda()) for lo in self.lab.many([(self.asked(part), *j) for j in J])]

    def asked(self, part): return [p for p in self.D[part][0] if p[3] in self.src]

    def score(self, part, lo):
        """lo: logits for the prompts of `asked`, after an edit"""
        base = self.D[part][1]; S, N, say, src = self.S, self.N, self.say, self.src; lo = lo.reshape(len(base), len(src), 3, -1); b = base[:, S]; ok = (lo[:, :, 1:].argmax(3) == b[:, :, 1:].argmax(3)).all(2); p = b[:, :, 1:].log_softmax(3); kl = (p.exp() * (p - lo[:, :, 1:].log_softmax(3))).sum(3).mean(2)
        now, was, want = say(lo[:, :, 0]), say(b[:, :, 0]), say(base[:, N, 0]); r = dict(kept=round(ok.float().mean().item(), 4), kl=round(kl.mean().item(), 4), n=int(ok.numel()))
        if self.ring: known = was == S; hit = (now == N) & known; r.update(reach=round((hit.sum() / known.sum()).item(), 4), known=round(known.float().mean().item(), 3)); r["clean"] = round(((hit & ok).sum() / known.sum()).item(), 4)
        else:                                               # how much of the way to the answer about the real sentence; an answer that lost name or city has gone nowhere
            far = (was - want).abs(); gain = far - (now - want).abs(); r.update(reach=round((gain.sum() / far.sum()).item(), 4), moved=round((now - was).mean().item(), 3), wanted=round((want - was).mean().item(), 3)); r["clean"] = round(((torch.where(ok, gain, torch.minimum(gain, torch.zeros_like(gain)))).sum() / far.sum()).item(), 4)
        return r


def better(x): return x[0]["clean"], x[0]["reach"], -x[0]["kl"]


def go(lab, name, kinds=KINDS):
    B = Bench(lab, name); H, V, src, nxt, judge, layers = B.H, B.V, B.src, B.nxt, B.judge, B.layers

    def edits(kind, layer, k, out=None):
        """out: the step that the fit does not see. k: rank, or for a vector its strength"""
        s = [v for v in src if v != out]; a, b = H[:, s, layer], H[:, [nxt(v) for v in s], layer]
        if kind.startswith("swap"): e = swap(LENS[kind[5:]][layer], k); return lambda h, v: e(h, v, nxt)
        if kind.startswith("affine-in"): f = fit(a.flatten(0, 1), b.flatten(0, 1), "affine", span=LENS[kind[10:]][layer]); return lambda h, v: f(h)
        if kind == "lookup": T = (H[:, [nxt(v) for v in range(V)], layer] - H[:, :, layer]).mean(0); return lambda h, v: h + T[v]
        f = fit(a.flatten(0, 1), b.flatten(0, 1), kind, k or 1); return (lambda h, v: h + k * (f(h) - h)) if kind == "mean" else (lambda h, v: f(h))

    def unseen(kind, layer, k):
        E = {o: edits(kind, layer, k, o) for o in src}

        def edit(h, v):
            out = h.clone()
            for o in v.unique().tolist(): out[v == o] = E[o](h[v == o], v[v == o])
            return out
        return edit

    R = {}; LENS = vectors(lab, B.words, H, layers, {k.split("-")[-1] for k in kinds}) if any("-" in k for k in kinds) else {}
    for kind, knobs in dict(mean=(.5, 1, 2, 4, 8, 16), affine=(4, 11, 16), ridge=(4, 11, 16), shuffled=(8,), lookup=(0,), **{"swap-logit": (2, 4, 8, 16), "swap-J": (2, 4, 8, 16), "swap-J++": (2, 4, 8, 16), "affine-in-J": (0,), "affine-in-J++": (0,)}).items():
        if kind not in kinds: continue
        v, l, k = max([(judge("val", l, edits(kind, l, k)), l, k) for l in layers for k in knobs], key=better); r = dict(seen=dict(judge("test", l, edits(kind, l, k)), layer=l, knob=k))
        v, l, k = max([(judge("val", l, edits(kind, l, k), True), l, k) for l in layers for k in knobs], key=better); r["wide"] = dict(judge("test", l, edits(kind, l, k), True), layer=l, knob=k)
        if kind != "lookup" and "swap" not in kind: v, l, k = max([(judge("val", l, unseen(kind, l, k)), l, k) for l in layers for k in knobs], key=better); r["unseen"] = dict(judge("test", l, unseen(kind, l, k)), layer=l, knob=k)
        R[kind] = r; f = lambda w: f"{w} L{r[w]['layer']:<2d} {r[w]['knob']:<3g} reach {r[w]['reach']:5.2f} kept {r[w]['kept']:.2f} clean {r[w]['clean']:5.2f} KL {r[w]['kl']:.2f}" if w in r else " " * 58
        print(f"{name:12s} {kind:13s} {f('seen')} | {f('unseen')} | {f('wide')}", flush=True)
    return R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--kinds", default=",".join(KINDS)); p.add_argument("--concepts", default=",".join(TASK)); a = p.parse_args(); lab = Lab(a.model); f = f"{HERE}/results/steer_{a.model.split('/')[-1]}.json"; O = json.load(open(f)) if os.path.exists(f) else {}
    print(a.model)
    for n in a.concepts.split(","): O.setdefault(n, {}).update(go(lab, n, a.kinds.split(","))); json.dump(O, open(f, "w"), indent=1)
