"""The one-pass idea detector on what the model itself writes: 300 tokens, the requests of long.py.
    python -m shapes.idea_long MODEL          -> data/long_idea_<model>.json (the texts), results/long_idea_<model>.json
    python -m shapes.idea_long judge MODEL    -> the same texts, read by Mistral 5 Nano (QENano running)

At every written token the detector sees the mean state of the current sentence up to here (it starts anew after . ! ? or a new line), at the layer of the edit; where it opens, the token gets the vector.
  always | gate    on every written token, or behind the detector            x1, x2    the strength that idea.py chose, and twice that
  open scene, plain   share of the written tokens at which the detector opens, in scenes and in plain answers        untouched ...   share of the answers that stay the same, letter for letter
  strange, loop    as in long.py. The requests themselves are not edited"""
import json, sys
import numpy as np, torch
from . import idea as I
from . import long
from .idea import EVERY, LAMS, TEACH, Sentences, cv, out_of_fold, run, teach
from .record import HERE
from .steer import Lab

WHAT = dict(long.WHAT, politeness="How politely do the people in it, or the text itself, treat others? 0 = insulting, 9 = very polite")


@torch.inference_mode()
def write(lab, X, layer=None, push=None, gate=None, ends=None, n=300):
    w = max(map(len, X)); x = torch.full((len(X), w), lab.tok.pad_token_id); m = torch.zeros_like(x); H = []; now = {}; was = []
    for i, t in enumerate(X): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1

    def hook(_, __, o):
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] > 1: now["sum"] = torch.zeros(len(X), h.shape[2], device=0).double(); now["n"] = torch.zeros(len(X), 1, device=0); return o      # the request
        z = h[:, 0].float(); now["sum"] += z; now["n"] += 1; on = gate(now["sum"] / now["n"]) if gate else torch.ones(len(X), dtype=torch.bool, device=0); was.append(on.cpu()); h[on, 0] = (z[on] + push).to(h.dtype); stop = ends[now["ids"]]; now["sum"][stop] = 0; now["n"][stop] = 0; return o
    if push is not None: H = [lab.m.get_input_embeddings().register_forward_hook(lambda _, a, __: now.__setitem__("ids", a[0][:, -1])), lab.L[layer].register_forward_hook(hook)]
    try: y = lab.m.generate(x.cuda(), attention_mask=m.cuda(), max_new_tokens=n, do_sample=False, pad_token_id=lab.tok.pad_token_id)[:, w:].tolist()
    finally: [h.remove() for h in H]
    eos = lab.tok.eos_token_id; Y = [t[:t.index(eos)] if eos in t else t for t in y]; return Y, [float(np.mean([bool(on[i]) for on in was[:len(t)]])) for i, t in enumerate(Y)] if was else None


def main(model):
    from .quality import wiki
    lab = Lab(model); lab.enc = enc = lambda t: lab.tok.encode(t, add_special_tokens=False); L = sorted({round(len(lab.L) * d) for d in I.DEPTH}); name = model.split("/")[-1]; R = json.load(open(f"{HERE}/results/idea_{name}.json")); W = [t[:32] for t in wiki(lab.tok, 300, 200)]; X = [enc(lab.head + q + lab.end) for q, _ in long.ASKS]; scene = np.array([k == "scene" for _, k in long.ASKS])
    size = lab.m.get_input_embeddings().weight.shape[0]; ends = torch.tensor([any(c in s for c in ".!?\n") for s in lab.tok.batch_decode([[i] for i in range(size)])], device=0); base, _ = write(lab, X); l0 = long.loss(lab, X, base); T = {"none": lab.tok.batch_decode(base)}; O = {}; loop = lambda t: (lambda g: 1 - len(set(g)) / max(1, len(g)))([tuple(t[i:i + 4]) for i in range(len(t) - 3)])
    for c in [c for c in R if "edit" in R[c] and "foreign" in R[c]]:
        r = R[c]["edit"]["vector so far"]; l, k = r["layer"], r["knob"]; i = L.index(l); S = Sentences(lab, c, W); M = run(lab, S.X, grab=[l])[0][:, 0]; pos = S.at("fit", *EVERY); d = M[pos[S.rating[pos] >= 6.5]].mean(0) - M[pos[S.rating[pos] <= 2.5]].mean(0); lam = max(LAMS, key=lambda v: cv(S, M, TEACH["all"], v)); ix, y, _, g = teach(S, M, TEACH["all"], lam); s = g(torch.ones(len(ix), dtype=torch.bool, device=0)); t = out_of_fold(S, M, TEACH["all"], lam)[y < 0].quantile(.98); gate = lambda h: s(h) > t
        for f in (1, 2):
            for q, op in (("always", None), ("gate", gate)):
                Y, on = write(lab, X, l, f * k * d, op, ends); dl = long.loss(lab, X, Y) - l0; same = np.array([a == b for a, b in zip(Y, base)]); key = f"{c} {q} x{f}"; T[key] = lab.tok.batch_decode(Y); v = O[key] = dict(layer=l, knob=f * k, strange=float(np.nanmean(dl)), loop=float(np.mean([loop(a) for a in Y])), loop_before=float(np.mean([loop(a) for a in base])), untouched_scenes=float(same[scene].mean()), untouched_plain=float(same[~scene].mean()), open_scene=float(np.mean(np.array(on)[scene])), open_plain=float(np.mean(np.array(on)[~scene])), length=float(np.mean([len(a) for a in Y])))
                print(f"{key:24s} L{l} {f * k}: open in scenes {v['open_scene']:.0%}, plain answers {v['open_plain']:.1%} | untouched scenes {v['untouched_scenes']:.0%}, plain answers {v['untouched_plain']:.0%} | strange {v['strange']:+.2f} nats, loops {v['loop']:.2f} (before {v['loop_before']:.2f}), {v['length']:.0f} tokens\n      {T[key][1][:260]!r}", flush=True)
        json.dump(O, open(f"{HERE}/results/long_idea_{name}.json", "w"), indent=1); json.dump(T, open(f"{HERE}/data/long_idea_{name}.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__": long.judge(sys.argv[2], "long_idea", WHAT) if sys.argv[1] == "judge" else main(sys.argv[1])
