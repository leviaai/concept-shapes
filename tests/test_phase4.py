"""Phase 4 on the smallest model: the gate does what it says. Needs the card."""
import pytest, torch
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")


@pytest.fixture(scope="module")
def b():
    from phase3.night.engine import Model
    return Model("Qwen/Qwen2.5-0.5B-Instruct")


def setup(b):
    from phase3.night.directions import stretch
    from phase3.night.stories import prose
    from phase4.gate import Gated
    R = prose(range(3), 1, 5); P = Gated(b, [r["pieces"]["none"] for r in R]); W = stretch(P, R); g = torch.Generator(device=0).manual_seed(0); D = torch.zeros(len(b.parts), W.shape[-1], b.d, device=0); D[1::2] = .6 * torch.randn(D[1::2].shape, generator=g, device=0); return P, dict(D=D, W=W, mode="late")


def agree(x, y): return float((x == y).float().mean())


def test_gate_always_is_the_plain_edit_and_never_is_no_edit(b):
    P, e = setup(b); w = lambda e: P.write(e, 2, 24, seed=3); plain, clean = w(e), w(None); always = w(dict(e, gate="always")); ha = P.hq.clone(); never = w(dict(e, gate="never")); hn = P.hq.clone()
    assert agree(plain, clean) < .9                                          # the edit does something
    assert agree(always, plain) > .9 and agree(never, clean) > .9            # rounding in half precision may turn a word late in a text
    for h, q, y in ((ha, e, always), (hn, None, never)): s = P.states(q, y); ok = P.alive(y)[..., None]; assert float(((h - s).float() * ok).norm() / (s.float() * ok).norm()) < .08


def test_gate_by_time(b):
    P, e = setup(b); clean = P.write(None, 2, 24, seed=3); late = P.write(dict(e, gate=lambda t, n: n >= 10), 2, 24, seed=3); assert agree(late[:, :10], clean[:, :10]) > .95 and agree(late[:, 10:], clean[:, 10:]) < agree(late[:, :10], clean[:, :10])


def test_feeling_rule():
    from phase4.gate import GATES
    f = GATES["feeling"]; assert f("George reached the hut. He felt", 9) and f("with a mix of", 3) and not f("He felt glad. Then the storm", 9) and not f("George finally reached", 4)


def keyed(b):
    from phase3.night.directions import stretch
    from phase3.night.stories import prose
    from phase4.keygate import Keyed
    R = prose(range(3), 1, 5); P = Keyed(b, [r["pieces"]["none"] for r in R]); W = stretch(P, R); g = torch.Generator(device=0).manual_seed(0); D = torch.zeros(len(b.parts), W.shape[-1], b.d, device=0); D[1::2] = .6 * torch.randn(D[1::2].shape, generator=g, device=0); return P, dict(D=D, W=W, mode="late")


def far(P, a, b, y): ok = P.alive(y)[..., None]; x, z = P.states(a, y).float(), P.states(b, y).float(); return float(((x - z) * ok).norm() / (z * ok).norm())


def test_empty_copies_change_little_and_open_copies_act_like_the_edit(b):
    P, e = keyed(b); y = P.write(None, 2, 24, seed=3); L, H = len(b.L), b.m.config.num_key_value_heads; w = b.d // H; zero = far(P, dict(e, copy={}), None, y); plain = far(P, e, None, y)
    assert zero < .1 * plain                                                 # copies in no head: nothing happens (rounding)
    every = {(l, h): torch.zeros(w) for l in range(L) for h in range(H)}; opened = dict(e, copy=every); assert far(P, opened, e, y) < plain       # copies with the same keys go the edit's way
    x = P.states(None, y); assert torch.equal(x, P.states(None, y)) and P.mask.shape[1] == P.w          # nothing is left behind


def test_logistic_and_slow_dimensions(b):
    from phase4.keygate import auc, logistic, slow
    g = torch.Generator().manual_seed(1); X = torch.randn((4000, 6), generator=g, dtype=torch.double); y = (X[:, 0] - X[:, 2] + .3 * torch.randn(4000, generator=g, dtype=torch.double) > 0).float(); w = logistic(X, y, 1e-3); assert auc((X @ w).numpy(), y.numpy()) > .97 and float(w[0]) > 0 > float(w[2])
    s = slow(b); assert 10 < int(s.sum()) < len(s)


def test_a_sentence_beside_the_clean_memory(b):
    from phase3.night.stories import prose
    from phase4.extra import Extra
    R = prose(range(3), 1, 5); V = lambda s: [[*r["pieces"]["none"][:4], *([("why", s)] if s else []), *r["pieces"]["none"][4:]] for r in R]; P, Q = Extra(b, V("")), Extra(b, V(" It was exactly what everybody had been dreading.")); y = P.write(None, 2, 24, seed=3); e = dict(extra=(Q, "why"))
    assert .01 < far(P, e, None, y) < 1 and P.mask.shape[1] == P.w and torch.equal(P.write(None, 2, 24, seed=3), y)
    n = P.nats(P.states(e, y), P.states(None, y), y)[0]; assert torch.isfinite(n).all() and float(n.sum()) > 0


def test_turned_keys_stand_where_they_should(b):
    """the sentence read behind k more tokens of padding text and turned back is the sentence read in place (first layer: keys depend on the token and its place only)"""
    from phase4.extra import Extra
    S = ("why", " It was exactly what everybody had been dreading."); T = ("task", "\n\nGo on."); P = Extra(b, [[("outcome", "The rain had stopped."), T]]); near, off = Extra(b, [[("outcome", "The rain had stopped."), S, T]]), Extra(b, [[("outcome", "In the garden behind the house the rain had stopped at last, and it was late."), S, T]]); to = P.at(("outcome",)); a = P.longer(dict(extra=(near, "why"))); c = P.longer(dict(extra=(off, "why", to))); n = int(P.wide.shape[1])
    x, y = a.layers[0].keys[:, :, -n:].float(), c.layers[0].keys[:, :, -n:].float(); assert float((x - y).norm() / x.norm()) < .03
    z = P.longer(dict(extra=(off, "why"))).layers[0].keys[:, :, -n:].float(); assert float((x - z).norm() / x.norm()) > .1          # not turned: elsewhere


def test_gated_sentence(b):
    """always open: as if it had stood beside the memory from the start; never: nothing (the same words foretold from the same states; a sampled text may turn on a rounding)"""
    from phase4.extra import GatedExtra
    S = ("why", " It was exactly what everybody had been dreading."); A, T = ("outcome", "The rain had stopped. The guests came out."), ("task", "\n\nWhat happened, and how did they feel?"); P, Q = GatedExtra(b, [[A, T]] * 2), GatedExtra(b, [[A, S, T]] * 2); w = lambda e: P.write(e, 3, 24, seed=3); e = dict(extra=(Q, "why")); assert agree(w(dict(e, gate="always")), w(e)) > .9 and P.mask.shape[1] == P.w
    def off(h, q, y): s = P.states(q, y).float(); ok = P.alive(y)[..., None]; return float(((h.float() - s) * ok).norm() / (s * ok).norm())
    y = w(dict(e, gate="never")); h = P.hq.clone(); assert off(h, None, y) < .05 < .1 < off(h, e, y); print("never against no sentence", off(h, None, y), "against the sentence", off(h, e, y))


def test_sentence_and_edit_together_through_the_gate(b):
    from phase3.night.directions import stretch
    from phase3.night.stories import prose
    from phase4.extra import GatedExtra
    R = prose(range(3), 1, 5); S = ("why", " It was exactly what everybody had been dreading."); P, Q = (GatedExtra(b, [[*r["pieces"]["none"][:4], *x, *r["pieces"]["none"][4:]] for r in R]) for x in ([], [S])); W = stretch(P, R); g = torch.Generator(device=0).manual_seed(0); D = torch.zeros(len(b.parts), W.shape[-1], b.d, device=0); D[1::2] = .6 * torch.randn(D[1::2].shape, generator=g, device=0); e = dict(D=D, W=W, mode="late", extra=(Q, "why")); y = P.write(dict(e, gate="always"), 2, 24, seed=3); h = P.hq.clone(); ok = P.alive(y)[..., None]; off = lambda q: float(((h.float() - P.states(q, y).float()) * ok).norm() / (h.float() * ok).norm())
    both, one, two = off(e), off(dict(extra=(Q, "why"))), off(dict(D=D, W=W, mode="late")); print("together", both, "sentence alone", one, "edit alone", two); assert both < .4 * min(one, two)          # both are there, as without a gate


def test_reread_prompt_takes_over(b):
    """always open: as if the other prompt had been there from the start"""
    from phase4.extra import GatedExtra
    from phase3.night.engine import Prompts
    A, S, T = ("outcome", "The rain had stopped. The guests came out."), ("why", " It was exactly what everybody had been dreading."), ("task", "\n\nWhat happened, and how did they feel?"); P, Q = GatedExtra(b, [[A, T]] * 2), Prompts(b, [[A, S, T]] * 2); y = P.write(dict(reread=Q, gate="always"), 2, 24, seed=3); h = P.hq.clone().float(); ok = P.alive(y)[..., None]; off = lambda X: float(((h - X.states(None, y).float()) * ok).norm() / (h * ok).norm()); assert off(Q) < .06 and off(P) > 2 * off(Q)
    assert agree(P.write(dict(reread=Q, gate="never"), 2, 24, seed=3)[:, :8], P.write(None, 2, 24, seed=3)[:, :8]) > .9
