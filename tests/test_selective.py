import math
import pytest, torch
from selective.maths import D, Address, basis, cancel, commitment, corrected, gate, isometry, moves, repair, tilt
from shapes.fields import fit


@pytest.fixture(autouse=True)
def same(): torch.manual_seed(0)


rand = lambda *s: torch.randn(*s, dtype=D)


def test_blind_gate_is_the_constrained_optimum():
    x, y, B = rand(40, 20), rand(40), basis(rand(20, 5)); w, b = gate(x, y, B); X = x - x.mean(0); off = X - (X @ B) @ B.T; r = 1e-2 * (off ** 2).sum(1).mean()
    assert torch.allclose(w, corrected(x, y, B, r), atol=1e-9) and (B.T @ w).abs().max() < 1e-12
    loss = lambda v: ((y - y.mean() - X @ v) ** 2).sum() + r * v @ v
    for _ in range(20): v = rand(20); v = v - B @ (B.T @ v); assert loss(w + 1e-3 * v) >= loss(w)


def test_blind_gate_ignores_its_own_writer_and_dies_when_the_writer_owns_everything():
    a = rand(64, 30); e = fit(a, a + rand(64, 30), "affine", 6); B = moves(e); w, b = gate(rand(50, 30), rand(50), B); h = rand(80, 30); assert ((e(h) - h) @ w).abs().max() < 1e-9 and w.norm() > 1e-6
    once = torch.where((h @ w + b > 0)[:, None], e(h), h); assert ((once @ w + b > 0) == (h @ w + b > 0)).all()
    w, _ = gate(rand(50, 30), rand(50), torch.eye(30, dtype=D)); assert w.norm() < 1e-12


def test_address_reads_moves_and_keeps_the_rest():
    M, L = rand(25, 7), rand(25, 25); A = Address(M, L @ L.T); h = rand(50, 25); p = torch.arange(7).roll(-1); back = torch.arange(7).roll(1); z = A.z(h); t = A.permute(h, p)
    assert torch.allclose(A.z(M.T), torch.eye(7, dtype=D), atol=1e-8) and torch.allclose(z.sum(1), torch.ones(50, dtype=D)) and torch.allclose(A.permute(M.T, p), M.T[p], atol=1e-7)
    assert torch.allclose(A.z(t)[:, p], z, atol=1e-7) and torch.allclose(t - A.z(t) @ M.T, h - z @ M.T, atol=1e-7) and torch.allclose(A.permute(t, back), h, atol=1e-7)


def test_transport_keeps_order_and_closes_the_gap():
    M = rand(25, 10); A = Address(M); s = torch.tensor([4., 6., 2.5], dtype=D); h = A.curve(s); f = lambda s: 8 + .3 * (s - 8); assert torch.allclose(A.place(h), s, atol=1e-8) and torch.allclose(A.place(A.transport(h, f)), torch.tensor([6.8, 7.4, 6.35], dtype=D), atol=1e-7)


def test_an_even_cycle_is_a_reflection():
    """+1 on twelve months has determinant -1 on the contrasts and no real logarithm; on seven days it is a rotation"""
    for v, d in ((12, -1), (7, 1)):
        Q = torch.linalg.svd(torch.eye(v, dtype=D) - 1 / v)[0][:, :v - 1]; P = Q.T @ torch.eye(v, dtype=D)[torch.arange(v).roll(-1)] @ Q; assert abs(float(torch.det(P)) - d) < 1e-9
        assert ((torch.linalg.eigvals(P) + 1).abs() < 1e-9).any() == (v == 12)


def test_any_table_of_pairs_fits_into_the_edit():
    """with as many dimensions as values less one, a senseless shuffle is learned as well as the order: landing on the right value is no proof of a rule"""
    M = rand(40, 8) * 5; x = M.T.repeat(30, 1) + .05 * rand(240, 40); p = torch.tensor([3, 0, 6, 1, 7, 2, 4, 5])
    for q in (p, torch.arange(8).roll(-1)): e = Address(M); assert (e.permute(x, q) - M.T[q].repeat(30, 1)).norm(dim=1).max() < 1.


def test_commitment_numbers_of_the_text():
    V = torch.tensor([.1, .7], dtype=D); assert abs(float((V ** 2).mean() / V.mean()) - .625) < 1e-12
    k = torch.distributions.Binomial(4, V.repeat(100000)).sample(); p, a = commitment(k, 4); assert abs(p - .4) < .01 and abs(a - .625) < .01 and abs(float(((k / 4) ** 2).mean() / p) - .625) > .05          # the naive square is too high
    assert .05 ** (1 / 29) > .9 and .05 ** (1 / 59) > .95 and .05 ** (1 / 28) < .9


def test_tilt_gain():
    p = rand(50).softmax(0); V = torch.rand(50, dtype=D); v = float((p * V ** 2).sum() - (p * V).sum() ** 2)
    for e in (1e-4, 1e-3): q = tilt(p, V, e); assert abs(float((q * V).sum() - (p * V).sum()) / math.sqrt(2 * e * v) - 1) < .05 and abs(float((q * (q / p).log()).sum()) - e) < 1e-6


def test_cancel_repair_isometry():
    a, C = torch.tensor([3., 2.], dtype=D), torch.tensor([[1., -1.], [-2., 2.]], dtype=D); x = cancel(a, C, 5.); assert torch.allclose(x, torch.ones(2, dtype=D), atol=1e-5) and (C @ x).abs().max() < 1e-4
    r, g = rand(9), rand(9); u = repair(r, g); assert g @ u >= -1e-12 and torch.allclose(repair(u, g), u) and all((v - r).norm() >= (u - r).norm() - 1e-9 for v in (rand(200, 9) * 2 + r) if g @ v >= 0)
    L = rand(9, 9); G = L @ L.T + torch.eye(9, dtype=D); A = isometry(G, torch.linalg.qr(rand(9, 9))[0]); assert torch.allclose(A.T @ G @ A, G, atol=1e-8)


def test_least_kl_that_keeps_the_facts():
    """conditioning inside every stratum of facts keeps P(facts) and is the cheapest way to always succeed"""
    P = rand(4, 6).flatten().softmax(0).view(4, 6); S = torch.rand(4, 6) > .5; S[:, 0] = True; Q = P * S / (P * S).sum(1, keepdim=True) * P.sum(1, keepdim=True); kl = lambda q: float((q[S] * (q[S] / P[S]).log()).sum())
    assert torch.allclose(Q.sum(1), P.sum(1)) and abs(kl(Q) + float((P.sum(1) * ((P * S).sum(1) / P.sum(1)).log()).sum())) < 1e-12
    for _ in range(50): q = Q * (.3 * rand(4, 6)).exp(); q = q / q.sum(1, keepdim=True) * P.sum(1, keepdim=True); assert kl(q) >= kl(Q) - 1e-12


def test_a_missing_value_is_placed_between_its_neighbours():
    a = torch.linspace(0, 3, 10, dtype=D); M = torch.stack([a, a ** 2 / 3]).T @ rand(2, 25) * 3; keep = [i for i in range(10) if i != 4]; A = Address(M[keep].T, at=keep); h = A.transport(M[2:3], lambda s: s + 2); assert (h - M[4:5]).norm() < .2 * (M[2] - M[4]).norm()
    t = torch.arange(12, dtype=D) * 2 * math.pi / 12; M = torch.stack([t.sin(), t.cos()], 1) @ torch.linalg.qr(rand(25, 2))[0].T * 5; A = Address(M.T + 1e-3 * rand(25, 12), period=12); assert torch.allclose(A.transport(M, lambda s: s + 1), M.roll(-1, 0), atol=.05)


def test_steps_back_and_forth_and_the_reflection():
    from selective.maths import free, times
    M = rand(12, 40) * 3; x = M.repeat(20, 1) + .05 * rand(240, 40); y = M.roll(-1, 0).repeat(20, 1) + .05 * rand(240, 40); e, r = free(x, y, 11), fit(x, y, "affine", 11); near = lambda h, s: float((torch.cdist(h, M).argmin(1) == (torch.arange(240) + s) % 12).double().mean())
    assert torch.allclose(times(e, -3)(times(e, 3)(x)), x, atol=1e-6) and torch.allclose(times(r, 1)(x), r(x), atol=1e-9)
    for s in (1, 2, 3, -3): assert near(times(e, s)(x), s) == 1.
    assert near(times(r, 3)(x), 3) < 1.


def test_share_fixed_by_the_beginning():
    import numpy as np
    from selective.last import fixed
    g = np.random.default_rng(0); G = {s: {a: list(m + g.normal(0, 1, 4)) for a, m in enumerate(g.normal(0, 1, 4) + 5 * g.normal())} for s in range(4000)}; assert abs(fixed(G) - .5) < .03
    G = {s: {a: list(g.normal(0, 1, 4)) for a in range(4)} for s in range(4000)}; assert abs(fixed(G)) < .03


def test_compared_needs_a_lead_over_the_best_rival():
    from selective.layouts import compared
    c = compared(torch.tensor([[2., .5, -1.], [3., 2.8, 0.], [-4., -1., -3.]])); assert torch.allclose(c, torch.tensor([[1.5, -1.5, -3.], [.2, -.2, -3.], [-3., 2., -2.]])); assert (c > 1).tolist() == [[True, False, False], [False, False, False], [False, True, False]]
