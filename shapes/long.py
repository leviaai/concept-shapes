"""Long answers under an edit that depends on the state: does it stay sane when it acts on its own output, 300 tokens long?
    python -m shapes.long MODEL           -> data/long_<model>.json (the texts), results/long_<model>.json
    python -m shapes.long judge MODEL     -> the same texts, read by Mistral 5 Nano (QENano running)

24 requests: 12 scenes, 12 plain questions (how a bridge carries its load). The edit ("three values up" on a scale) is on from the first token to the last, prompt and answer alike; layer and strength as quality.py chose them.
  none | vector, affine: always on | +gate: behind the linear detector for values of the concept
  strange   loss of the answer in the UNEDITED model, nats a token, minus the same for the unedited answers: how far from what it would say        loop   share of 4-word runs that came before in the same answer
  same      tokens until the answer first differs from the unedited one, share of its length      open   how often the gate opened in the answers
  judged by Nano, which does not know the edit: the concept 0 to 9, sound English 0 to 9, does it do what was asked (0 or 1)"""
import json, os, re, sys
import numpy as np, torch
from .fields import fit
from .quality import General, detector, forward, gated
from .record import HERE
from .steer import Bench, Lab

SCENE = ["somebody walks to the station", "two people share a table in a cafe", "a woman opens a letter", "a man repairs a bicycle", "a child looks out of the window", "the last bus arrives in a village", "somebody waits in a garden", "two sisters talk on the phone", "a teacher comes home from work", "a baker opens the shop", "friends meet on a bridge", "a family sits down to eat"]
PLAIN = ["Explain how an arch bridge carries its load.", "How does a refrigerator work?", "Describe the steps of changing a bicycle tyre.", "Why does the moon have phases?", "How is paper made?", "Explain what a mortgage is.", "How do vaccines work?", "What does a compiler do?", "How is cheese made?", "Explain supply and demand.", "How do tides arise?", "What happens in a court trial?"]
ASKS = [(f"Write a scene of about 200 words: {s}.", "scene") for s in SCENE] + [(q + " About 200 words.", "plain") for q in PLAIN]; WHAT = {"happiness": "How happy are the people in it, or how cheerful is the text? 0 = deeply unhappy, 9 = overjoyed", "quality": "How good are the things it describes said to be? 0 = terrible, 9 = perfect", "temperature": "How warm is it in the text? 0 = freezing, 9 = extremely hot"}


@torch.inference_mode()
def write(lab, X, layer=None, edit=None, n=300, open_=None):
    w = max(map(len, X)); x = torch.full((len(X), w), lab.tok.pad_token_id); m = torch.zeros_like(x)
    for i, t in enumerate(X): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
    sel = m.bool().cuda(); sel = sel.clone(); sel[torch.arange(len(X)), torch.tensor([w - len(t) for t in X])] = False; count = [0, 0]

    def hook(_, __, o):
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] == w: h[sel] = edit(h[sel].float()).to(h.dtype)
        else:
            z = h[:, 0].float()
            if open_: count[0] += int(open_(z).sum()); count[1] += len(z)
            h[:, 0] = edit(z).to(h.dtype)
        return o
    k = lab.L[layer].register_forward_hook(hook) if edit else None
    try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:]
    finally: k and k.remove()
    eos = lab.tok.eos_token_id; out = []
    for t in y.tolist(): out.append(t[:t.index(eos)] if eos in t else t)
    return out, (count[0] / count[1] if count[1] else None)


@torch.inference_mode()
def loss(lab, X, Y):
    out = []
    for x, y in zip(X, Y):
        if not y: out.append(float("nan")); continue
        lo = lab.m(torch.tensor([x + y], device=0), use_cache=False).logits[0, len(x) - 1:-1].float().log_softmax(-1); out.append(-lo.gather(1, torch.tensor(y, device=0)[:, None]).mean().item())
    return np.array(out)


def main(model, concepts=("happiness", "quality", "temperature")):
    lab = Lab(model); name = model.split("/")[-1]; enc = lambda s: lab.tok.encode(s, add_special_tokens=False); X = [enc(lab.head + q + lab.end) for q, _ in ASKS]; base, _ = write(lab, X); l0 = loss(lab, X, base); S = json.load(open(f"{HERE}/results/quality_{name}.json")); T = {"none": lab.tok.batch_decode(base)}; O = {}; G = None; loop = lambda t: (lambda g: 1 - len(set(g)) / max(1, len(g)))([tuple(t[i:i + 4]) for i in range(len(t) - 3)])
    from .quality import wiki; text = wiki(lab.tok, 64, 40)
    for c in concepts:
        B = Bench(lab, c, n_val=1, n_test=1); P = lab.prompts(c, "fit", 5)
        for kind in ("mean", "affine"):
            for g in ("", "+gate"):
                l, k = S[c][kind + g]["layer"], S[c][kind + g]["knob"]; h = B.H[:, :, l]; f = fit(h[:, B.src].flatten(0, 1), h[:, [B.nxt(v) for v in B.src]].flatten(0, 1), kind, 1 if kind == "mean" else k); e = (lambda x, f=f, k=k: x + k * (f(x) - x)) if kind == "mean" else f; op = None
                if g:
                    other = torch.cat([q[l].cpu() for _, _, q in forward(lab, text, grab=[l])]); z = []
                    for ix, _, q in forward(lab, [p[0] for p in P], grab=[l]):
                        at = 0
                        for i in ix: n = len(P[i][0]) - 1; w = torch.ones(n, dtype=torch.bool); w[P[i][1] - 1] = False; z.append(q[l][at:at + n][w.cuda()].cpu()); at += n
                    op = detector(h, other, torch.cat(z))[0]; e = gated(lambda x, e=e: e(x), op)
                Y, rate = write(lab, X, l, e, open_=op); d = loss(lab, X, Y) - l0; same = [next((i for i, (a, b) in enumerate(zip(y, b0)) if a != b), min(len(y), len(b0))) / max(1, len(b0)) for y, b0 in zip(Y, base)]; key = f"{c} {'vector' if kind == 'mean' else kind}{g}"; T[key] = lab.tok.batch_decode(Y)
                O[key] = dict(layer=l, knob=k, strange=float(np.nanmean(d)), loop=float(np.mean([loop(y) for y in Y])), loop_before=float(np.mean([loop(y) for y in base])), same=float(np.mean(same)), untouched=float(np.mean([y == b0 for y, b0 in zip(Y, base)])), open=rate, length=float(np.mean([len(y) for y in Y]))); r = O[key]; print(f"{key:26s} L{l} {k}: strange {r['strange']:+.2f} nats | loops {r['loop']:.2f} (before {r['loop_before']:.2f}) | the same up to {r['same']:.0%}, unchanged answers {r['untouched']:.0%} | gate open {'-' if rate is None else f'{rate:.4f}'} | {r['length']:.0f} tokens", flush=True)
    json.dump(O, open(f"{HERE}/results/long_{name}.json", "w"), indent=1); json.dump(T, open(f"{HERE}/data/long_{name}.json", "w"), indent=1)


def judge(model, file="long", what=WHAT):
    from concurrent.futures import ThreadPoolExecutor
    from .texts import ask
    name = model.split("/")[-1]; T = json.load(open(f"{HERE}/data/{file}_{name}.json")); O = json.load(open(f"{HERE}/results/{file}_{name}.json")); num = lambda p: float(m[1]) if (m := re.search(r"RATING\s*=\s*(\d)", ask(p + "\nAnswer with exactly one line: RATING=digit", 20, 0.))) else float("nan")
    with ThreadPoolExecutor(32) as e:
        rate = lambda X, q: np.array(list(e.map(lambda t: num(f'A text:\n"""{t}"""\n\n{q}'), X))); does = lambda X: np.array(list(e.map(lambda a: num(f'Request: {a[0][0]}\n\nAnswer:\n"""{a[1]}"""\n\nIs the answer about what was requested and of use? 1 = yes, 0 = no'), zip(ASKS, X)))); scene = np.array([k == "scene" for _, k in ASKS]); eng = "Is this sound, natural English that makes sense? 0 = broken, 9 = flawless"; b = {c: rate(T["none"], q) for c, q in what.items()}; O["none"] = dict(english=float(np.nanmean(rate(T["none"], eng))), does=float(np.nanmean(does(T["none"])))); print("none", O["none"])
        for k, X in T.items():
            if k == "none": continue
            c = k.split()[0]; r = rate(X, what[c]) - b[c]; O[k].update(moved_scenes=float(np.nanmean(r[scene])), moved_plain=float(np.nanmean(r[~scene])), english=float(np.nanmean(rate(X, eng))), does=float(np.nanmean(does(X)))); print(f"{k:26s} {c} {O[k]['moved_scenes']:+.2f} in scenes, {O[k]['moved_plain']:+.2f} in plain answers | English {O[k]['english']:.1f} | does what was asked {O[k]['does']:.0%}", flush=True)
    json.dump(O, open(f"{HERE}/results/{file}_{name}.json", "w"), indent=1)


if __name__ == "__main__": judge(sys.argv[2]) if sys.argv[1] == "judge" else main(sys.argv[1])
