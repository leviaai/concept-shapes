"""Is the bend of a scale INTENSITY? A test in which the last word is always the same, so that it cannot be how rare the word is.
    python -m shapes.intensity MODEL     -> results/intensity_<model>.json

"Anna from Paris felt a bit sad / sad / very sad / extremely sad", and the same with happy. At the last word, behind every layer:
  push      state(extremely sad) - state(slightly sad), the same for happy. A line of happiness would have them point in OPPOSITE ways (extremely sad is further down, extremely happy further up); a shared intensity, the SAME way
  shared    cosine of the two pushes, noise-free (halves of the sentences), after the push of adjectives that have no scale (`extremely wooden` - `slightly wooden`) has been taken out of both: what `extremely` leaves behind in any word
  bend      cosine of the mean push with the bend of the list of words (miserable ... ecstatic), which never contains these words or `extremely`; `line` the same with its line (the difference of the pushes against it: `line of difference`)
  chance    the same cosines with the bend of other orders of the list: p = share of 1,000 shuffled orders that do as well"""
import json, sys
import numpy as np, torch
from .concepts import BY_NAME
from .geometry import components
from .record import HERE
from .steer import TASK, TASK2, Bench, Lab
from .steer_names import CITIES, NAMES
from .survey import MID

PAIR = {"happiness": ("sad", "happy"), "temperature": ("cold", "hot"), "quality": ("bad", "good"), "size": ("small", "big"), "danger": ("safe", "dangerous"), "politeness": ("rude", "polite")}; PLAIN = ["wooden", "Italian", "round", "local", "blue", "empty", "married", "plastic"]; HOW = ["slightly", "a bit", "", "very", "extremely"]; N = 20


def states(lab, ops, tail, words, seed):
    """[words, degrees, sentences, layers, width] at the last token of the word"""
    import random
    r = random.Random(seed); S = [(r.choice(NAMES), r.choice(CITIES), ops[j % len(ops)]) for j in range(N)]; E = lambda t: lab.tok.encode(t, add_special_tokens=False); h = E("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"); P = []
    for w in words:
        for d in HOW:
            for a, b, op in S: t = h + E(" ".join(x for x in (f"{a} from {b} {op}", d, w) if x)); P.append((t + E(".")[:1], len(t) - 1, range(len(h), len(t)), 0, 0))
    x = lab.run(P, states=True); return x.view(len(words), len(HOW), N, *x.shape[1:]).double()


def main(model):
    lab = Lab(model); O = {}; n = len(lab.L); mid = [l for l in range(n) if MID[0] <= (l + 1) / n <= MID[1]]; cos = lambda a, b: float(torch.cosine_similarity(a, b, 0)); print(model)
    for name, (lo, hi) in PAIR.items():
        T = {**TASK, **TASK2}[name]; B = Bench(lab, name, n_val=1, n_test=1); c = B.c; keep = [i for i, v in enumerate(c.values) if v not in (lo, hi)]; X = states(lab, T[0], T[1], [lo, hi] + PLAIN, name); R = []
        for l in mid:
            Y = X[:, :, :, l]; push = Y[:, 3:].mean(1) - Y[:, :2].mean(1); base = push[2:].mean((0, 1)); Q = base / base.norm(); P = push - (push @ Q)[..., None] * Q       # [words, sentences, width]
            g = torch.Generator().manual_seed(0); sh = []
            for _ in range(20): o = torch.randperm(N, generator=g); a, b = (P[:, o[i::2].cuda()].mean(1) for i in (0, 1)); num = (a[0] @ b[1] + b[0] @ a[1]) / 2; sh.append(float(num / ((a[0] @ b[0]).clamp_min(1e-9) * (a[1] @ b[1]).clamp_min(1e-9)).sqrt()))
            C = B.H[:, keep, l].double().mean(0); C = C - C.mean(0); s = np.array([c.coord[i] for i in keep], float); F = {k: torch.tensor(v[:, 0], device=0) for k, v in components(s).items()}; m = P.mean(1); up = m[0] + m[1]; dif = m[1] - m[0]; rng = np.random.default_rng(0); null = {k: [] for k in F}
            perm = [rng.permutation(len(keep)) for _ in range(1000)]; z = torch.stack([torch.stack([F[k][torch.tensor(p, device=0)] for p in perm]) for k in ("line", "bend")]) @ C; z = z / z.norm(dim=-1, keepdim=True); real = {k: F[k] @ C for k in F}
            R.append(dict(shared=float(np.mean(sh)), bend=cos(up, real["bend"]), line=cos(dif, real["line"]), bend_dif=cos(dif, real["bend"]), line_up=cos(up, real["line"]), p_bend=float(((z[1] @ (up / up.norm())) >= cos(up, real["bend"])).double().mean()), p_line=float(((z[0] @ (dif / dif.norm())) >= cos(dif, real["line"])).double().mean()), plain=cos(base, real["bend"])))
        O[name] = dict(words=(lo, hi), layers=R, **{k: round(float(np.median([r[k] for r in R])), 3) for k in R[0]}); r = O[name]
        print(f"{name:12s} pushes of {lo} and {hi}: cosine {r['shared']:+.2f} (one line: -1, intensity: +1) | both together along the list's bend {r['bend']:+.2f} (p {r['p_bend']:.3f}), its line {r['line_up']:+.2f} | their difference along the line {r['line']:+.2f} (p {r['p_line']:.3f}) | push of words without a scale along the bend {r['plain']:+.2f}", flush=True)
    json.dump(O, open(f"{HERE}/results/intensity_{model.split('/')[-1]}.json", "w"), indent=1)


if __name__ == "__main__": main(sys.argv[1])
