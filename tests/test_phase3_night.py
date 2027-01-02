"""The engine of the night on a tiny random model in float32: the ways of writing an edit, and the gradient against finite differences."""
import numpy as np, pytest, torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the night runs on the card")


class Tok:
    """whole words; every new word gets the next number"""
    eos_token_id, pad_token_id = 1, 0
    def __init__(self): self.v = {}
    def encode(self, s, add_special_tokens=False):
        import re
        return [self.v.setdefault(w, len(self.v) + 2) for w in re.findall(r"\n+| ?[A-Za-z']+| ?[^A-Za-z\s]", s)]
    def decode(self, x): return " ".join(map(str, x))


@pytest.fixture(scope="module", params=["Qwen2", "Olmo2"])
def b(request):
    import transformers
    from phase3.night.engine import Model
    torch.manual_seed(0); m = getattr(transformers, request.param + "ForCausalLM")(getattr(transformers, request.param + "Config")(vocab_size=900, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)).cuda().float().eval(); m.requires_grad_(False); q = Model.__new__(Model); q.set(m, Tok(), ("say : ", " . go")); return q


@pytest.fixture(scope="module")
def made(b):
    from phase3.night.engine import Prompts
    from phase3.night.score import ROLES, roles
    from phase3.night.stories import BANK, rows
    R = rows(list(BANK)[:3], 1, 5); P = Prompts(b, [r["pieces"]["none"] for r in R]); M = roles(P, R); W = torch.stack([M == k for k in range(len(ROLES))], -1).float(); g = torch.Generator(device=0).manual_seed(0); D = torch.randn(len(b.parts), len(ROLES), b.d, generator=g, device=0) * .3; Y = P.write(None, 1, 12, seed=3).clone(); return R, P, W, D, Y


def logp(P, e, Y, **k): h = P.states(e, Y, **k); return P.nats(h, h, Y)[1]


def test_every_token_has_one_kind(made):
    from phase3.night.score import ROLES
    R, P, W, D, Y = made; assert torch.equal(W.sum(-1), P.mask.float()); n = W.sum(1); assert (n[:, ROLES.index("outcome stop")] == 1).all() and (n[:, ROLES.index("after name")] == 1).all() and (n[:, ROLES.index("after stop")] == 1).all() and (n[:, ROLES.index("motive stop")] == 1).all()


def test_ways_of_writing(b, made):
    """one token, last layer: nothing of the stretch reads it again, so add and clean are the same; late is not the same when earlier layers are edited, because later tokens have then read the edit"""
    from phase3.night.score import ROLES
    R, P, W, D, Y = made; one = W * 0; k = ROLES.index("after stop"); one[..., k] = W[..., k]; c = P.record(); base = logp(P, None, Y); e = D * 0; e[-2:] = D[-2:]; a, q = (logp(P, dict(D=e, W=one, mode=m), Y, clean=c) for m in ("add", "clean")); assert torch.allclose(a, q, atol=1e-3) and (a - base).abs().max() > 2e-3; a, l = (logp(P, dict(D=D, W=one, mode=m), Y) for m in ("add", "late")); assert (a - l).abs().max() > 1e-3 and (a - base).abs().max() > 1e-3
    assert torch.allclose(logp(P, dict(D=D * 0, W=W, mode="late"), Y), base, atol=1e-3) and torch.allclose(logp(P, dict(D=D * 0, W=W, mode="clean"), Y, clean=c), base, atol=1e-3)
    span = W * 0; s = [ROLES.index(x) for x in ("after", "after name", "after stop")]; span[..., s] = W[..., s]; assert (logp(P, dict(D=D, W=span, mode="add"), Y) - logp(P, dict(D=D, W=span, mode="clean"), Y, clean=c)).abs().max() > 1e-4


def test_late_is_adding_to_the_memory_before_rotation(b, made):
    """with an edit on the last prompt tokens but one, add and late can only differ through the last token's own layers, so an edit of the LAST layer is the same"""
    R, P, W, D, Y = made; e = D * 0; e[-2:] = D[-2:]; w = W * 0; w[..., 10:13] = W[..., 10:13]; assert torch.allclose(logp(P, dict(D=e, W=w, mode="add"), Y), logp(P, dict(D=e, W=w, mode="late"), Y), atol=1e-3) and (logp(P, dict(D=e, W=w, mode="late"), Y) - logp(P, None, Y)).abs().max() > 1e-3


@pytest.mark.parametrize("mode", ["add", "late"])
def test_gradient_is_the_slope(b, made, mode):
    """a tiny random OLMo divides its minute values by their own size behind the attention, so its slope holds only for very small steps"""
    from phase3.night.score import grads
    R, P, W, D, Y = made; g, l = grads(b, P, Y, W, mode); assert torch.allclose(l, logp(P, None, Y), atol=1e-2); u = 2e-4 if "Olmo" in type(b.m).__name__ else 2e-2; slope = (logp(P, dict(D=D * u, W=W, mode=mode), Y) - logp(P, dict(D=-D * u, W=W, mode=mode), Y)) / (2 * u); mine = torch.einsum("nrpd,prd->n", g, D); assert torch.allclose(slope, mine, atol=.03 * float(mine.abs().max()) + 1e-3), (slope, mine)





def test_the_kept_memory_is_the_same(b, made):
    """reading the unedited prompt once must change nothing: neither the texts nor the chances, and no edit may leak into the next"""
    from phase3.night.engine import Prompts
    R, P, W, D, Y = made; e = dict(D=D, W=W, mode="late"); new = lambda: Prompts(b, [x["pieces"]["none"] for x in R]); p = new(); order = [p.write(e, 3, 8, seed=1), p.write(None, 3, 8, seed=1), p.write(e, 3, 8, seed=1), p.write(None, 3, 8, seed=1)]; assert torch.equal(order[0], order[2]) and torch.equal(order[1], order[3]) and torch.equal(order[0], new().write(e, 3, 8, seed=1)) and torch.equal(order[1], new().write(None, 3, 8, seed=1)); x = new(); a = p.record(); c = x.record(); assert all(torch.equal(a[q], c[q]) for q in a); assert torch.equal(p.states(e, Y), new().states(e, Y))

def test_an_edit_for_every_row(b, made):
    R, P, W, D, Y = made; x = torch.arange(1, P.n + 1, device=0).float(); own = torch.stack([D * v for v in x], 1); one = logp(P, dict(D=own, W=W, mode="late"), Y); each = torch.stack([logp(P, dict(D=D * v, W=W, mode="late"), Y)[i] for i, v in enumerate(x)]); assert torch.allclose(one, each, atol=2e-3) and not torch.allclose(one, logp(P, dict(D=D, W=W, mode="late"), Y), atol=1e-3)

def test_gradient_at_an_edit_already_there(b, made):
    from phase3.night.score import grads
    R, P, W, D, Y = made; olmo = "Olmo" in type(b.m).__name__; x, u = (2e-4, 1e-4) if olmo else (.3, 1e-2); base = [D[q][None].expand(P.n, -1, -1) * x for q in range(len(b.parts))]; g, l = grads(b, P, Y, W, "late", base); assert torch.allclose(l, logp(P, dict(D=D * x, W=W, mode="late"), Y), atol=1e-2); slope = (logp(P, dict(D=D * (x + u), W=W, mode="late"), Y) - logp(P, dict(D=D * (x - u), W=W, mode="late"), Y)) / (2 * u); mine = torch.einsum("nrpd,prd->n", g, D); assert torch.allclose(slope, mine, atol=.05 * float(mine.abs().max()) + 1e-3), (slope, mine)

def test_cost_is_kl(b, made):
    """the exact cost a token is never negative, and its mean over many own texts is the mean log-ratio"""
    R, P, W, D, _ = made; e = dict(D=D * 2, W=W); Y = P.write(e, 200, 10, seed=1); K, q, p = P.nats(P.states(e, Y), P.states(None, Y), Y); assert K.min() > -1e-4; a, c = K.sum(1).mean(), (q - p).mean(); assert abs(a - c) < 4 * (q - p).std() / len(q) ** .5 + 1e-3


def test_withdrawal(b, made):
    """without an edit, taking it out changes nothing; with one, the words alone are what an unedited model makes of them"""
    R, P, W, D, _ = made; a = P.write(None, 3, 12, seed=4); assert all(torch.equal(a, P.write(None, 3, 12, seed=4, cut=(5, h))) for h in ("memory", "words"))
    e = dict(D=D * 4, W=W, mode="late"); q = P.write(e, 3, 12, seed=4); m, w = (P.write(e, 3, 12, seed=4, cut=(5, h)) for h in ("memory", "words")); assert torch.equal(q[:, :5], m[:, :5]) and torch.equal(q[:, :5], w[:, :5]) and not torch.equal(q, w) and not torch.equal(m, w)


def test_observer_projects_on_each_head_of_the_edit():
    from phase3.night.aim import heads, project
    D = torch.zeros(8, 3, 512); D[3, :, 128:256] = torch.randn(128); D[5, :, 384:512] = torch.randn(128); assert heads(D) == [(3, 1), (5, 3)]
    C = torch.randn(4, 8, 3, 512); z = project(C, D); v = D[5, 0, 384:512]; assert z.shape == (4, 2) and torch.allclose(z[:, 1], (C[:, 5, :, 384:512] @ v / v.norm()).mean(1), atol=1e-5)


def test_least_nats_is_small_for_small_movements_and_grows_as_the_square():
    from phase3.night.strict import least
    g = np.random.default_rng(0); f = g.normal(4, .5, (200, 200)); a, b = least(f, .05), least(f, .1); assert abs(a - .05 ** 2 / 2 / .25) < .001 and 3.5 < b / a < 4.5 and least(f, 50.) is None


def test_a_transplant_into_some_heads_leaves_the_others_clean():
    from phase3.night import configs

    c = {(18, "k_proj"): torch.zeros(2, 5, 512), (18, "v_proj"): torch.zeros(2, 5, 512)}; K = {p: torch.ones_like(v) for p, v in c.items()}; a, b = (configs.part_of(K, c, ((18, 1),), q) for q in (True, False))
    assert a[(18, "k_proj")].sum() == 0 and a[(18, "v_proj")][..., 128:256].eq(1).all() and a[(18, "v_proj")].sum() == 2 * 5 * 128; assert all(torch.equal(a[p] + b[p], K[p]) for p in c)


def test_foretold_tells_a_wish_from_a_mood():
    """planted: slopes along an edit that move the rating up in stories where the event happens and down where it does not -> turns; the same way in both -> does not turn"""
    from phase3.night.wishlaw import foretold
    g = np.random.default_rng(0); story = np.repeat(np.arange(80), 16); well = (story % 2); fam = story // 4; s = g.normal(size=len(story)); noise = g.normal(size=len(story)); h = np.where(well == 1, 1., -1.)
    w = foretold(s, .5 * s * h + noise, story, fam, well); m = foretold(s, .5 * s + noise, story, fam, well)
    assert w["turns"][1] > .3 and w["does_not_turn"][1] < 0 < w["does_not_turn"][2]
    assert m["does_not_turn"][1] > .3 and m["turns"][1] < 0 < m["turns"][2]


def test_tool_finds_the_sentences_of_a_person():
    from phase3.night.steer import split
    t = "The office wrote to all. Martin read the letter. He went down to the water. Ilse sold papers. She had a kiosk. It rained."
    on = lambda n: [s.strip() for g, s in split(t, n) if g == "outcome"]
    assert on("Martin") == ["Martin read the letter.", "He went down to the water."] and on("Ilse") == ["Ilse sold papers.", "She had a kiosk."]
    assert "".join(s for _, s in split(t, "Ilse")) == t


def test_verdict_resamples_families():
    """the interval must be wide when all stories of a family move together"""
    from phase3.night.verdict import boot
    g = np.random.default_rng(1); e = np.repeat(np.arange(20), 8); x = np.repeat(g.normal(size=20), 8); m, lo, hi, lo90, hi90 = boot(lambda i: x[i].mean(), e)
    assert abs(m - x.mean()) < 1e-3 and lo < lo90 < m < hi90 < hi and .6 < (hi - lo) / (2 * 1.96 * x[::8].std() / 20 ** .5) < 1.4
