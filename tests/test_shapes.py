"""Known shapes, hidden under what is special to each word, have to be found, and nothing where there is nothing.  No model needed."""
import re
import pytest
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
    if not torch.cuda.is_available(): pytest.skip("needs the card")
    from shapes.quality import detector, gated
    r = np.random.default_rng(0); H = ring_states(r).cuda() + 2 * torch.ones(64).cuda(); o = torch.tensor(r.normal(size=(4000, 64))); open_, seen = detector(H, o[:2000], o[2000:3000]); assert seen > .98 and open_(o[3000:].cuda()).double().mean() < .01
    x = o[3000:].cuda(); e = gated(lambda h: h + 1, open_); assert (e(x) - x).abs().sum(1).gt(0).sum() == open_(x).sum()


def test_tuning():
    from shapes.sae import tuning
    assert tuning(np.arange(10.), False) == "dial" and tuning(np.array([0, 0, 0, 3, 4, 3, 0, 0, 0, 0.]), False) == "bump" and tuning(np.array([0, 5, 0, 0, 0, 5, 0, 0.]), False) == "other"
    assert tuning(np.array([4, 3, 0, 0, 0, 0, 0, 3.]), True) == "bump" and tuning(np.array([4, 0, 0, 0, 0, 0, 0, 0.]), True) == "single"


def test_split_edit_moves_one_label_and_not_the_other():
    """two overlapping concepts in noise: the write direction moves its own reading by 1, the other's by 0, and two such edits can be swapped"""
    import torch
    from shapes.surgical import split
    r = np.random.default_rng(0); n, d = 4000, 40; a, b = r.integers(0, 2, n), r.integers(0, 2, n); u, v = r.normal(size=(2, d)); v = .6 * u + .8 * v; X = torch.tensor(np.outer(a, u) + np.outer(b, v) + .5 * r.normal(size=(n, d))); S = torch.eye(d).double() + .1; A, Bl = torch.tensor(a).double(), torch.tensor(b).double()
    Wa, ra, Ra = split(X, A, Bl[:, None], S); Wb, rb, Rb = split(X, Bl, A[:, None], S); assert abs(Wa @ ra - 1) < 1e-6 and abs(Wa @ Ra[:, 1]) < 1e-6
    fa = lambda h: h + ((1 - h @ ra)[:, None] * Wa); fb = lambda h: h + ((1 - h @ rb)[:, None] * Wb); assert (fa(fb(X)) - fb(fa(X))).abs().max() < .05 * (fa(fb(X)) - X).abs().max()


def test_baked_neurons_are_the_edit():
    """extra neurons = a linear map; with a detector: the map where it opens, exactly nothing far below"""
    import torch
    from shapes.bake import Wider, neurons
    g = torch.Generator().manual_seed(0); X = torch.randn(200, 32, generator=g).double(); M = torch.randn(32, 3, generator=g).double() @ torch.randn(3, 32, generator=g).double(); D = X @ M + 1; zero = lambda x: torch.zeros_like(x)
    y = Wider(zero, **neurons(X, D, r=5))(X.float()); assert (y - D).norm() / D.norm() < .05
    w = torch.zeros(32).double(); w[0] = 1; Z = X.clone(); Z[:, 0] = 5 + .1 * Z[:, 0]; D = Z @ M + 1; net = Wider(zero, **neurons(Z, D, det=(w, torch.tensor(2.)), r=5)); assert (net(Z.float()) - D).norm() / D.norm() < .05
    Z[:, 0] = -1; assert net(Z.float()).abs().max() < 1e-3 * D.abs().max()


def test_baked_neurons_are_saved_with_the_model():
    import io, torch
    from shapes.bake import Wider, neurons
    g = torch.Generator().manual_seed(0); X = torch.randn(80, 16, generator=g).double(); D = X @ torch.randn(16, 2, generator=g).double() @ torch.randn(2, 16, generator=g).double() + 1; old = torch.nn.Linear(16, 16); a = Wider(old, **neurons(X, D, r=3)); f = io.BytesIO(); torch.save(a.state_dict(), f); f.seek(0)
    b = Wider(torch.nn.Linear(16, 16), **{k: torch.zeros_like(v) for k, v in neurons(X, D, r=3).items()}); b.load_state_dict(torch.load(f)); assert torch.equal(a(X.float()), b(X.float())) and not torch.equal(a(X.float()), old(X.float()))


def test_order_beside_a_nuisance():
    """a bend that is only the nuisance's goes away when the nuisance is taken out, a bend of its own stays"""
    r = np.random.default_rng(0); rare = z * z + .05 * r.normal(size=12); a = look(rare[:, None]); b = look(rare[:, None], beside=[rare]); c = look(np.c_[z * z * 2], beside=[r.normal(size=12)])
    assert a["bend"]["read"] > .5 and b["bend"]["read"] < .2 and c["bend"]["read"] > .5, (a, b, c)


def test_q_values():
    from shapes.geometry import q_values
    assert np.allclose(q_values([.01, .02, .03, .04]), .04) and np.allclose(q_values([.5, .001]), [.5, .002])


def test_tuning_kinds():
    from shapes.sae import tuning
    M = np.array([[0, 1, 2, 3, 4, 5], [0, 0, 5, 4, 0, 0], [0, 0, 5, 0, 0, 0], [5, 0, 5, 0, 5, 0]], float); assert tuning(M, False).tolist() == ["dial", "bump", "single", "other"] and tuning(np.array([[5., 0, 0, 0, 0, 5]]), True).tolist() == ["bump"]


def test_recordings_without_every_concept(tmp_path, monkeypatch):
    """older recordings hold fewer concepts: the survey reports those that are there"""
    from shapes import survey
    for d in ("data", "results"): (tmp_path / d).mkdir()
    r = np.random.default_rng(0); np.savez(tmp_path / "data/tiny.npz", layers=np.array([.5]), month=r.normal(size=(8, 12, 2, 1, 16)).astype(np.float16)); monkeypatch.setattr(survey, "DATA", str(tmp_path / "data")); monkeypatch.setattr(survey, "HERE", str(tmp_path)); survey.main("tiny")
    import json; assert list(json.load(open(tmp_path / "results/shapes_tiny.json"))) == ["month"]


def test_packed_orders_differ_and_point_at_the_same_tokens():
    from shapes.record import packed
    Q = [[10 * i + j for j in range(3 + i % 4)] for i in range(50)]; P = [(1, len(q) - 1) for q in Q]
    for s in (0, 1): X, at = packed(Q, P, 1, 2, s); assert all(X[at[i][k]] == Q[i][P[i][k]] for i in range(50) for k in (0, 1))
    assert packed(Q, P, 1, 2, 0)[0] != packed(Q, P, 1, 2, 1)[0]


def test_ridge_weights_and_auc():
    from shapes.idea import auc, ridge
    g = torch.Generator().manual_seed(0); X = torch.randn(80, 30, generator=g).double(); w = torch.randn(30, generator=g).double(); f = ridge(X, X @ w, 1e-9); assert torch.allclose(f(X), X @ w, atol=1e-4); assert auc(torch.tensor([2., 3]), torch.tensor([0., 1])) == 1 and auc(torch.tensor([1.]), torch.tensor([1.])) == .5
    a = ridge(torch.cat([X, X[:5]]), torch.cat([X @ w, X[:5] @ w + 9]), .1, torch.cat([torch.ones(80), torch.zeros(5)])); b = ridge(X, X @ w, .1); assert torch.allclose(a(X), b(X), atol=.05)


def test_nano_layout():
    """40 mixers, 28 of them with experts, 4 with a dense part; and the 4-bit numbers"""
    from shapes.nano_model import FP4, blocks
    b = blocks(); assert len(b) == 40 and sum(x[1] for x in b) == 8 and sum(x[2] == "E" for x in b) == 28 and sum(x[2] == "-" for x in b) == 4 and [x[3] for x in b[:5]] == [1, 3, -1, 5, 7] and FP4.tolist()[:8] == [0, .5, 1, 1.5, 2, 3, 4, 6]


def test_many_edits_in_one_pass_keep_their_prompts():
    """the same prompt may come twice in a list, and an edit may take only some prompts: every answer has to come back to its own place"""
    import types
    from shapes.nano_edit import NanoLab

    def run(X, edits=(), **k):                              # a model that answers with the sum of the edited tokens
        out = [torch.tensor([[float(sum(x))] for x in X])]
        for _, w, f in edits: out.append(torch.stack([f(torch.tensor(X[i], dtype=torch.float32, device=DEV)[:, None], torch.full((len(X[i]),), i, device=DEV), torch.arange(len(X[i]), device=DEV)).sum(0).cpu() for i in w]))
        return out, None
    DEV = "cuda" if torch.cuda.is_available() else None
    if DEV is None: import pytest; pytest.skip("needs the card")
    lab = NanoLab.__new__(NanoLab); lab.n = types.SimpleNamespace(run=run); P = [([1, 2, 3], 1, range(0, 2), 0, 0), ([4, 5, 6], 2, range(1, 3), 1, 0), ([1, 2, 3], 1, range(0, 2), 0, 0)]; a, b = lab.many([(P, 0, lambda h, v: h + 10 * (v[:, None] + 1), False), (P[1:], 0, lambda h, v: h * 0, True)]); assert a[:, 0].tolist() == [16, 35, 16] and b[:, 0].tolist() == [4, 3]


def test_the_swaps_leave_the_questions_alone():
    """a swapped "person" in "What is the person's name?" looked like damage done by the edit"""
    from shapes.names import ASKW, OURS, SAY
    assert {"person", "card", "signed", "word", "city", "name"} <= OURS and all(w.lower() in OURS for t in [*ASKW, *SAY.values()] for w in re.findall("[A-Za-z]+", re.sub("{.*?}", "", t)))


def test_a_word_is_read_and_moved_by_its_name():
    """states that are a linear image of the embedding plus noise: names.py's map, learned on other words, reads and moves words it never met"""
    from shapes.follow import solve
    g = torch.Generator().manual_seed(0); E = torch.randn(400, 24, generator=g).double(); A = torch.randn(24, 64, generator=g).double(); S = E @ A + .3 * torch.randn(400, 64, generator=g).double(); f, _ = solve(E[:300], S[:300], .01); P = f(E)
    assert (torch.cdist(S[300:], P).argmin(1) == torch.arange(300, 400)).double().mean() > .95                          # read
    h = S[300:399] + f(E[301:400]) - f(E[300:399]); assert (torch.cdist(h, S).argmin(1) == torch.arange(301, 400)).double().mean() > .95      # moved to the next word
