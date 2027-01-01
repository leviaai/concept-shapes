"""P10: where does the switch of P6 sit, and can it be taken out?
    python -m phase2.switch MODEL      -> results/selective-phase2/<model>/switch.json
A state t of the way from one feeling word to another, 21 steps. one layer: written once behind layer l, everything after it is the model's own. held: the mixture of the two words' states OF EACH LAYER is written behind every layer of a band, so that no later block can pull the word to one side.
steepest: the largest share of the whole change that falls on one step of 5 % (.05 = a straight line, 1 = a switch)
inside: with the single early write, the steepest step of the state itself, read at later layers along the line between the two words: where does the state snap?
degrees: goals 1 to 8 through a curve set on the sentences of the lessons (other verbs, other names), error on the test sentences"""
import json, sys
import numpy as np, torch
from .emotion import FIT, TEST, folder, sentences, words
from .emotion import ASK, KEEP
from shapes.steer import Lab

PAIRS = (("sad", "cheerful"), ("troubled", "pleased"), ("miserable", "happy"), ("lonely", "grateful"), ("hopeless", "proud"), ("upset", "satisfied"), ("worried", "amused"), ("bitter", "glad")); N = 21


@torch.inference_mode()
def run(lab, X, put=None, grab=(), size=168):
    """put {layer: [n, width]}: the state of the word (place of each text in X = (ids, place)) -> logits, states of the word"""
    out, st = [], []
    for a in range(0, len(X), size):
        B = X[a:a + size]; w = max(len(x) for x, _ in B); x = torch.full((len(B), w), lab.tok.pad_token_id); m = torch.zeros_like(x); r = torch.arange(len(B), device=0); c = torch.tensor([w - len(t) + p for t, p in B], device=0); H = []; got = {}
        for i, (t, _) in enumerate(B): x[i, w - len(t):] = torch.tensor(t); m[i, w - len(t):] = 1
        for l, v in (put or {}).items():
            def f(_, __, o, v=v[a:a + size]): h = o[0] if isinstance(o, tuple) else o; h[r, c] = v.to(h.dtype); return o
            H.append(lab.L[l].register_forward_hook(f))
        for l in grab: H.append(lab.L[l].register_forward_hook(lambda _, __, o, l=l: got.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[r, c].float())))
        try: out.append(lab.m(x.cuda(), attention_mask=m.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float())
        finally: [h.remove() for h in H]
        if grab: st.append(torch.stack([got[l] for l in grab], 1))
    return (torch.cat(out), torch.cat(st)) if grab else torch.cat(out)


def main(model):
    lab = Lab(model); n = lab.m.config.num_hidden_layers; ALL = tuple(range(n)); W = [w for p in PAIRS for w in p]; E = lambda s: lab.tok.encode(s, add_special_tokens=False); dig = torch.tensor([E(str(i))[0] for i in range(10)], device=0); rate = lambda lo: (lo[:, dig].softmax(-1) * torch.arange(10., device=0)).sum(1); tail = E(f". {ASK['pleasant']}{lab.end}"); keep = [E(f". {q}{lab.end}") for q in KEEP]; O = dict(model=model); assert not [w for w, o in zip(*[words()[0], words()[2]]) if o and w in W]
    X, _ = sentences(lab, W, FIT, 10, 0); M = run(lab, [(x, len(x) - 1) for x in X], grab=ALL)[1].reshape(10, 16, n, -1).mean(0); base = sentences(lab, ["sad"], TEST, 6, 5)[0]; cal = sentences(lab, ["sad"], FIT, 6, 6)[0]; T = torch.linspace(0, 1, N, device=0); J = [(k, s, t) for k in range(8) for s in range(6) for t in range(N)]
    mix = lambda l, K, U: M[2 * K, l] + U[:, None] * (M[2 * K + 1, l] - M[2 * K, l])
    K = torch.tensor([k for k, _, _ in J], device=0); U = T[[t for _, _, t in J]]; late = [l for l in (4, 5, 7, 9, 11, 15, 19, 23) if l < n]
    bands = {**{f"layer {l}": (l,) for l in (1, 3, 7, 11, 15, 19)}, "held 3-7": ALL[3:8], "held 3-11": ALL[3:12], "held 3-15": ALL[3:16], "held 3-19": ALL[3:20], "held 3-27": ALL[3:], "held 11-19": ALL[11:20]}
    def curve(sent, L): return rate(run(lab, [(sent[s] + tail, len(sent[s]) - 1) for _, s, _ in J], {l: mix(l, K, U) for l in L})).reshape(8, 6, N)
    steep = lambda y: float(((y[..., 1:] - y[..., :-1]).max(-1).values / (y[..., -1] - y[..., 0]).clamp(min=1)).mean()); goals = np.arange(1, 9)
    for name, L in bands.items():
        y = curve(base, L); c = torch.cummax(curve(cal, L).mean(1), 1).values.cpu().numpy(); P = [(k, s, q) for k in range(8) for s in range(6) for q in goals]; u = torch.tensor([float(np.interp(q, c[k], T.cpu().numpy())) for k, _, q in P], device=0).float(); kk = torch.tensor([p[0] for p in P], device=0); pt = {l: mix(l, kk, u) for l in L}
        z = rate(run(lab, [(base[s] + tail, len(base[s]) - 1) for _, s, _ in P], pt)).reshape(8, 6, 8).cpu().numpy(); ok = torch.stack([run(lab, [(base[s] + q, len(base[s]) - 1) for _, s, _ in P], pt).argmax(1) == run(lab, [(base[s] + q, 0) for s in range(6)]).argmax(1)[[p[1] for p in P]] for q in keep], 1).all(1); e = np.abs(z - goals)
        O[name] = dict(steepest=round(steep(y), 3), error=round(float(e.mean()), 2), error_2_to_7=round(float(e[:, :, 1:7].mean()), 2), within_one=round(float((e <= 1).mean()), 2), spread=round(float(z.std(1).mean()), 2), ends=[round(float(y[..., 0].mean()), 2), round(float(y[..., -1].mean()), 2)], kept=round(float(ok.double().mean()), 3)); print(f"{name:11s}", O[name], flush=True)
    st = run(lab, [(base[s] + tail, len(base[s]) - 1) for _, s, _ in J], {3: mix(3, K, U)}, grab=late)[1].reshape(8, 6, N, len(late), -1); O["inside"] = {}
    for i, l in enumerate(late): h = st[:, :, :, i]; d = h[:, :, -1] - h[:, :, 0]; p = ((h - h[:, :, :1]) * d[:, :, None]).sum(-1) / d.pow(2).sum(-1)[..., None]; O["inside"][f"layer {l}"] = dict(steepest=round(float((p[..., 1:] - p[..., :-1]).max(-1).values.mean()), 3), halfway=round(float(p[..., N // 2].mean()), 2))
    print("inside, after one write at layer 3:", O["inside"], flush=True); json.dump(O, open(f"{folder(model)}/switch.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
