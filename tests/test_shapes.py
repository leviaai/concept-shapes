"""Known shapes, hidden under what is special to each word, have to be found, and nothing where there is nothing.  No model needed."""
import numpy as np, torch
from shapes.geometry import analyse, gram
from shapes.fields import fit

s = np.arange(12.); z = (s - s.mean()) / s.std(); w = 2 * np.pi * s / 12


def look(f, V=12, T=24, d=400, word=.5, noise=.5, seed=0, **k):
    """f: the shape. word: how much every value differs from its place on the shape, in every template alike"""
    r = np.random.default_rng(seed); M = np.linalg.qr(r.normal(size=(d, max(f.shape[1], 1))))[0].T[:f.shape[1]] * 9
    return analyse(gram(f @ M + r.normal(size=(T, 1, d)) + noise * r.normal(size=(T, V, d)) + word * r.normal(size=(1, V, d))), s, shuffles=200, **k)


def test_line():
    r = look(z[:, None]); assert r["line"]["read"] > .5 and r["line"]["p"] < .01 and r["bend"]["read"] < .1 and r["bend"]["p"] > .05, r


def test_arc():
    r = look(np.c_[z, z * z]); assert min(r[k]["read"] for k in r) > .5 and max(r[k]["p"] for k in r) < .01, r


def test_ring():
    r = look(np.c_[np.cos(w), np.sin(w)] * 1.4, period=12, cyclic=True); assert r["ring"]["read"] > .5 and r["ring"]["p"] < .01, r


def test_nothing():
    R = [look(np.zeros((12, 1)), seed=i, period=12) for i in range(20)]
    assert all(np.mean([r[k]["p"] < .05 for r in R]) <= .2 for k in R[0]) and np.mean([r[k]["read"] for r in R for k in r]) < .05


def test_fields():
    g = torch.Generator().manual_seed(0); a = torch.randn(400, 32, generator=g).double(); a[:, 2:] *= .1
    R = torch.eye(32).double(); c, t = np.cos(.5), np.sin(.5); R[:2, :2] = torch.tensor([[c, -t], [t, c]]); b = (a - 1) @ R.T + 1
    e = lambda k, i=0: ((fit(a[:300], b[:300], k, 4, seed=i)(a[300:]) - b[300:]).norm(dim=1) / (a[300:] - b[300:]).norm(dim=1)).mean().item()
    assert e("affine") < .15 and e("ridge") < .15 and e("mean") > .8 and np.mean([e("shuffled", i) for i in range(20)]) > .8      # in one plane a single shuffle can turn the right way by luck


def test_swap():
    from shapes.lens import swap
    V = torch.randn(5, 64); h = torch.randn(7, 64); v = torch.tensor([0, 1, 2, 3, 0, 1, 2]); o = swap(V, 1)(h, v, lambda s: s + 1)
    for i, s in enumerate(v.tolist()):
        B = V[[s, s + 1]] / V[[s, s + 1]].norm(dim=1, keepdim=True); P = torch.linalg.pinv(B.T); assert torch.allclose(P @ o[i], (P @ h[i]).flip(0), atol=1e-4)      # traded
        assert torch.allclose(o[i] - B.T @ (P @ o[i]), h[i] - B.T @ (P @ h[i]), atol=1e-4)                                                                          # and nothing else moved


def ring_states(rng, V=12, T=20, d=64, word=.0, noise=.05):
    import torch
    w = 2 * np.pi * np.arange(V) / V; U = np.linalg.qr(rng.normal(size=(d, 2)))[0]; X = np.stack([np.cos(w), np.sin(w)], 1) @ U.T * 3 + word * rng.normal(size=(V, d)); return torch.tensor(X[None] + noise * rng.normal(size=(T, V, d)))


def test_along_follows_a_ring_it_has_not_seen_whole():
    """a pure ring: the edit moves a value it never met onto its neighbour. With a strong mark for every single word it cannot, and must not seem to"""
    from shapes.concepts import BY_NAME
    from shapes.follow import along, reader
    c = BY_NAME["month"]; import torch
    for word, good in ((0., True), (3., False)):
        H = ring_states(np.random.default_rng(1), word=word); C = H.mean(0); ok = 0
        for o in range(12):
            keep = [v for v in range(12) if v not in (o, (o + 1) % 12)]; e = along(c, H, keep, 1, 1, 1.); ok += (torch.cdist(e(H[:, o]), C).argmin(1) == (o + 1) % 12).double().mean().item() / 12
        assert (ok > .95) == good and (good or ok < .3), (word, ok)


def test_detector_opens_on_the_value_only():
    import torch
    if not torch.cuda.is_available(): return
    from shapes.quality import detector, gated
    r = np.random.default_rng(0); H = ring_states(r).cuda() + 2 * torch.ones(64).cuda(); o = torch.tensor(r.normal(size=(4000, 64))); open_, seen = detector(H, o[:2000], o[2000:3000]); assert seen > .98 and open_(o[3000:].cuda()).double().mean() < .01
    x = o[3000:].cuda(); e = gated(lambda h: h + 1, open_); assert (e(x) - x).abs().sum(1).gt(0).sum() == open_(x).sum()


def test_tuning():
    from shapes.sae import tuning
    assert tuning(np.arange(10.), False) == "dial" and tuning(np.array([0, 0, 0, 3, 4, 3, 0, 0, 0, 0.]), False) == "bump" and tuning(np.array([0, 5, 0, 0, 0, 5, 0, 0.]), False) == "other"
    assert tuning(np.array([4, 3, 0, 0, 0, 0, 0, 3.]), True) == "bump" and tuning(np.array([4, 0, 0, 0, 0, 0, 0, 0.]), True) == "single"
