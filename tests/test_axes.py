"""The separate read and write with labels that go together: shapes.surgical.conditional_axes, split and every way protect.py and surgical.py use them. No model, no card."""
import numpy as np, pytest, torch
from shapes.surgical import conditional_axes, independent, split


def world(rho=.8, cos=.6, sd=(1., 1.), n=6000, d=40, noise=.3, seed=0, extra=0):
    """states = labels times KNOWN directions, plus noise. Two labels with correlation rho and standard deviations sd, `extra` more independent ones"""
    g = torch.Generator().manual_seed(seed); k = 2 + extra; U, _ = torch.linalg.qr(torch.randn(d, k, generator=g).double()); B = U.clone(); B[:, 1] = cos * U[:, 0] + (1 - cos ** 2) ** .5 * U[:, 1]
    Z = torch.randn(n, k, generator=g).double(); Z = Z - Z.mean(0); Z = Z @ torch.linalg.inv(torch.linalg.cholesky(Z.T @ Z / n)).T; Y = Z.clone(); Y[:, 1] = rho * Z[:, 0] + (1 - rho ** 2) ** .5 * Z[:, 1]; Y[:, :2] *= torch.tensor(sd).double()
    return Y @ B.T + noise * torch.randn(n, d, generator=g).double(), Y, B


def reads(X, Y, **k): return split(X, Y[:, 0], Y[:, 1:], torch.eye(X.shape[1]).double(), ridge=1e-6, **k)


@pytest.mark.parametrize("rho", [0., .4, .8, -.8])
@pytest.mark.parametrize("cos", [0., .6])
@pytest.mark.parametrize("sd", [(1., 1.), (1., 4.), (3., .5)])
def test_readings_are_the_conditional_effects(rho, cos, sd):
    X, Y, B = world(rho, cos, sd); W, r, R = reads(X, Y); I = torch.eye(2).double()
    assert (R.T @ B - I).abs().max() < .06, R.T @ B                     # reads the true directions: this is what tells a right answer from a swapped one
    assert abs(W @ R[:, 0] - 1) < 1e-8 and abs(W @ R[:, 1]) < 1e-8      # writes one and not the other


def test_the_old_formula_is_wrong_with_correlated_labels_and_hides_it():
    X, Y, B = world(.8, .6); W, _, R = reads(X, Y, norm="marginal"); assert (R.T @ B - torch.eye(2).double()).abs().max() > .5          # mixes the two directions ...
    assert abs(W @ R[:, 0] - 1) < 1e-8 and abs(W @ R[:, 1]) < 1e-8                                                                      # ... and R'W = I does not show it
    true = lambda W: (torch.linalg.pinv(B) @ W); new = true(reads(X, Y)[0]); old = true(W); assert abs(new[1] / new[0]) < .05 < .3 < abs(old[1] / old[0])      # the old write moves the protected trait


def test_where_old_and_new_agree():
    X, Y, _ = world(0., .6, n=20000)
    for P in (Y[:, :1], Y): a, b = (split(X, P[:, 0], P[:, 1:], torch.eye(40).double(), norm=n) for n in ("marginal", "conditional")); assert torch.allclose(a[0], b[0], atol=.02) and torch.allclose(a[1], b[1], atol=.02)
    X, Y, _ = world(.8, .6); a, b = (split(X, Y[:, 0], Y[:, :0], torch.eye(40).double(), norm=n) for n in ("marginal", "conditional")); assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])      # no protected label: nothing to mix up


def test_four_protected_traits():
    X, Y, B = world(.7, .5, (1., 2.), extra=3); W, r, R = reads(X, Y); assert R.shape[1] == 5 and (R.T @ B - torch.eye(5).double()).abs().max() < .08 and (R.T @ W)[1:].abs().max() < 1e-8


def test_nearly_the_same_label_still_works_and_the_same_label_does_not():
    X, Y, B = world(.995, .3, noise=.05, n=20000); assert (reads(X, Y)[2].T @ B - torch.eye(2).double()).abs().max() < .15
    K = torch.eye(40).double(); Y2 = torch.cat([Y[:, :1], 2 * Y[:, :1] + 1], 1); C = (X - X.mean(0)).T @ (Y2 - Y2.mean(0)) / len(X)
    with pytest.raises(ValueError): conditional_axes(K, C, Y2, K)
    W, r, R = split(X, Y2[:, 0], Y2[:, 1:], K); assert R.shape[1] == 1      # split drops the copy and says so by the number of readings


def test_rank_deficient_blocks():
    g = np.random.default_rng(0); who = torch.tensor(np.eye(4)[g.integers(0, 4, 3000)]); y = torch.tensor(g.integers(0, 2, 3000).astype(float)); full = torch.cat([y[:, None], who], 1); assert independent(full) == [0, 1, 2, 3]      # a complete one-hot block has one column too many
    assert independent(torch.cat([full, torch.ones(3000, 1).double()], 1)) == [0, 1, 2, 3]
    X = full @ torch.randn(5, 30, generator=torch.Generator().manual_seed(0)).double() + .1 * torch.tensor(g.normal(size=(3000, 30))); W, r, R = split(X, y, who, torch.eye(30).double()); assert R.shape[1] == 4 and torch.isfinite(W).all() and abs(W @ r - 1) < 1e-8
    with pytest.raises(ValueError): split(X, torch.ones(3000).double(), who, torch.eye(30).double())


def test_order_of_two_affine_edits():
    """A then B against B then A: the difference is (AB - BA)h + (A - I)b - (B - I)a"""
    g = torch.Generator().manual_seed(1); A, B = (torch.eye(6).double() + .2 * torch.randn(6, 6, generator=g).double() for _ in range(2)); a, b, h = (torch.randn(6, generator=g).double() for _ in range(3)); I = torch.eye(6).double()
    assert torch.allclose((A @ (B @ h + b) + a) - (B @ (A @ h + a) + b), (A @ B - B @ A) @ h + (A - I) @ b - (B - I) @ a)
