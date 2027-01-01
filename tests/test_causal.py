"""The mathematics of causal/ against cases with a known answer (CPU)."""
import numpy as np, pytest, torch


def test_a_swap_is_a_mirror():
    """lens.swap by a part a = h - 2 a d (d'h): 1 is the exact swap, every strength above it overshoots"""
    from causal.maths import mirror
    from shapes.lens import swap
    g = torch.Generator().manual_seed(0)
    for n in (4, 32):
        for a in (0, .25, .5, .75, 1, 2, 16):
            V = torch.randn(2, n, generator=g); h = torch.randn(9, n, generator=g).double(); d = mirror(V[0].double(), V[1].double()); new = swap(V, a)(h, torch.zeros(9, dtype=torch.long), lambda s: 1); assert torch.allclose(new, h - 2 * a * (h @ d)[:, None] * d, atol=1e-5); assert torch.allclose(new @ d, (1 - 2 * a) * (h @ d), atol=1e-5)
    B = V.double() / V.double().norm(dim=1, keepdim=True); c = lambda x: x @ torch.linalg.pinv(B); assert torch.allclose(c(swap(V, 1)(h, torch.zeros(9, dtype=torch.long), lambda s: 1)), c(h).flip(1), atol=1e-5)


def test_setting_a_coordinate_sets_only_that():
    from causal.maths import set_to
    g = torch.Generator().manual_seed(1); d = torch.randn(16, generator=g).double(); d = d / d.norm(); mu, h = torch.randn(16, generator=g).double(), torch.randn(7, 16, generator=g).double(); new = set_to(h, d, mu, 3.); P = torch.eye(16).double() - d[:, None] * d
    assert torch.allclose((new - mu) @ d, torch.full((7,), 3.).double()) and torch.allclose(new @ P, h @ P) and torch.allclose((set_to(h, d, mu, 3., .5) - mu) @ d, ((h - mu) @ d + 3) / 2)


def pairs(G, b, n=400, width=12, seed=0):
    g = torch.Generator().manual_seed(seed); r = len(G); U = torch.linalg.qr(torch.randn(width, r, generator=g).double())[0]; z = torch.randn(n, r, generator=g).double() @ torch.diag(torch.linspace(1, 2, r).double()) + 1; rest = torch.randn(n, width, generator=g).double(); rest = rest - rest @ U @ U.T; return z @ U.T + rest, (z @ torch.as_tensor(G).double().T + torch.as_tensor(b).double()) @ U.T + rest, U


def test_flow_keeps_the_radius_halfway():
    from causal.maths import Flow
    from shapes.fields import fit
    a = np.pi / 2; G = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); x, y, U = pairs(G, [0., 0.]); e = fit(x, y, "affine", span=U.T, ridge=1e-9); F = Flow(e); assert F.part == 1 and F.error < 1e-9
    h = U[:, 0][None]; half = F(h, .5); assert abs((half @ U).norm() - 1) < 1e-3 and abs(((h + .5 * (e(h) - h)) @ U).norm() - .5 ** .5) < 1e-3          # along the circle, and across it
    assert torch.allclose(F(h, 1.), e(h), atol=1e-6) and torch.allclose(F(F(h, .3), .7), F(h, 1.), atol=1e-9) and torch.allclose(F(F(h, 1.), -1.), h, atol=1e-9) and torch.equal(F(h, 0.), h)


def test_flow_of_a_shift_is_the_scaled_shift():
    from causal.maths import Flow
    from shapes.fields import fit
    x, y, U = pairs(np.eye(3), [1., -2., 0.]); e = fit(x, y, "affine", span=U.T, ridge=1e-9); F = Flow(e); assert torch.allclose(F(x, .25), x + .25 * (e(x) - x), atol=1e-4)          # for a straight concept the flow can add nothing


def test_half_turn_and_reflection():
    from causal.maths import half_turn, real_log
    import scipy.linalg as sl
    Q = np.diag([-1., -1., 1.]); assert np.allclose(sl.expm(half_turn(Q)), Q); K, M, part = real_log(Q); assert part < 1 and np.allclose(sl.expm(K), M) and np.abs(K.imag).max() == 0 and np.allclose(M @ M.T, np.eye(3))
    with pytest.raises(ValueError): real_log(np.diag([-1., 1., 1.]))
    K, M, part = real_log(np.diag([2., .5])); assert part == 1 and np.allclose(K, np.diag(np.log([2., .5])))


def test_least_disturbance_with_protected_answers():
    """two pushes that both leak, and cancel each other's leak"""
    from causal.maths import least, retained
    R = np.array([[1., .8], [.6, -.3]]); M = np.diag([1., 2.]); u = least(M, R, [1., 0.]); assert np.allclose(R @ u, [1, 0]) and np.isclose(u @ M @ u, 1 / retained(M, R, 0, [1])[1] ** 2, rtol=1e-4)
    free, held, part = retained(M, R, 0, [1]); assert np.isclose(free, np.sqrt(1 + .64 / 2), rtol=1e-4) and 0 < held < free and np.isclose(part, held / free) and np.isclose(retained(M, R, 0, [])[2], 1)
    with pytest.raises(ValueError): least(np.eye(1), [[1.], [.6]], [1., 0.])          # one push alone cannot
    assert retained(np.eye(2), [[1., 0.], [2., 0.]], 0, [1])[2] < 1e-4          # the same lever: nothing is left
    rng = np.random.default_rng(0); R = rng.normal(size=(3, 8)); A = rng.normal(size=(8, 8)); M = A @ A.T; u = least(M, R, [1, 0, 0]); N = np.linalg.svd(R)[2][3:]; assert all((u + e @ N) @ M @ (u + e @ N) >= u @ M @ u - 1e-6 for e in rng.normal(size=(50, 5)) * .1)
    s = least(M, R, [1, 0, 0], soft=1e-9); assert np.allclose(s, u, atol=1e-4) and np.linalg.norm(least(M, R, [1, 0, 0], soft=1e3)) < np.linalg.norm(u)


def test_bound():
    from causal.maths import bound
    assert np.isclose(bound(.2, .8), .8317766) and bound(.3, .3) == 0 and bound(0, .5) == float("inf") and np.isclose(bound(.25, 1), np.log(4)) and bound(.5, 0) == np.log(2)


def test_fisher_is_the_kl_of_small_pushes():
    from causal.maths import fisher
    g = torch.Generator().manual_seed(0); lo = torch.randn(40, 30, generator=g).double(); J = torch.randn(3, 40, 30, generator=g).double(); p = lo.softmax(-1); F = fisher(J, p); assert torch.allclose(F, F.T)
    for e in torch.eye(3).double() * 1e-3: q = lo + torch.einsum("k,kpw->pw", e, J); kl = (p * (p.log() - q.log_softmax(-1))).sum(-1).mean(); assert torch.isclose(kl, e @ F @ e / 2, rtol=1e-2)


def test_forecast_finds_an_effect_that_depends_on_the_state():
    from causal.forecast import Forecast, choose
    g = torch.Generator().manual_seed(0); H = torch.randn(300, 8, generator=g).double(); u = (torch.randint(-3, 4, (300,), generator=g) * 2.).double(); y = (4.5 + H[:, 0] + .3 * u * (H[:, 1] > 0)).clamp(0, 9); grp = torch.arange(300) % 5; a, b = slice(0, 240), slice(240, 300); e = {}
    for k in ("from push", "from state", "state + push", "state x push"): e[k] = float((Forecast(k, H[a], u[a], y[a], choose(k, H[a], u[a], y[a], grp[a]))(H[b], u[b]) - y[b]).square().mean())          # squares: an effect on half of the cases leaves the mean absolute error of its average as it is
    assert e["state x push"] < e["state + push"] < min(e["from push"], e["from state"])
    F = Forecast("state x push", H[a], u[a], y[a], .03); h = torch.zeros(2, 8).double(); h[:, 1] = 2; best = F.best(h, [-6., -3., 0., 3., 6.], torch.tensor([1., 8.])); assert best[0] < 0 < best[1] and F.best(h, [-6., 0., 6.], F(h, torch.zeros(2).double()).float()).abs().max() == 0


def test_low_rank_change_starts_at_nothing():
    from causal.distil import Low
    l = torch.nn.Linear(12, 7); w = Low(l, r=3); x = torch.randn(5, 12); assert torch.equal(w(x), l(x)); w.b.data.normal_(); assert torch.allclose(w(x) - l(x), x @ w.a.T @ w.b.T * 2, atol=1e-5)


def test_crossed_reviews():
    from causal.verdict import PLACE, SAYS, texts
    T = texts(("hotel", "clinic"), "test", 4, 0); assert len(T) == 2 * 5 * 3 * 4 and abs(np.corrcoef([t["e"] for t in T], [t["v"] for t in T])[0, 1]) < 1e-9 and all(len(p) == 6 for p in PLACE.values())
    for t in T: assert sum(a in t["text"] for a, _ in PLACE[t["place"]]) == 4 * t["e"] and any(s in t["text"] for s in SAYS["test"][2 * t["v"]])
    assert not {s for v in SAYS["fit"].values() for s in v} & {s for v in SAYS["test"].values() for s in v}


def test_clean_memory_leaves_only_the_newest_push():
    """causal.ways.write on a tiny random model against a loop without any cache: `clean` = at each step only the newest token is pushed; otherwise all written tokens are. And `add` is the benchmark's own writer"""
    from types import SimpleNamespace as N
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from behave.control import Controller
    from behave.write import noise, pick, write as old
    from causal.ways import write
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).eval().float(); D = torch.randn(32, generator=torch.Generator().manual_seed(0)); Xs = [[5, 6, 7, 8], [9, 10], [11, 12, 13, 14, 15]]

    class Tok:
        pad_token_id, eos_token_id = 0, 1
        def decode(self, t, skip_special_tokens=False): return " ".join(map(str, t))
    b = N(lab=N(m=m, tok=Tok(), L=m.model.layers), ids=lambda q: q, eos={1}); rows = [dict(body=x, id=str(i), seed=0, u=6.) for i, x in enumerate(Xs)]; got = {c: [[int(t) for t in r["text"].split()] for r in write(b, rows, 1, lambda h, u, r: h + u[:, None] * D, clean=c, n=16)] for c in (True, False)}

    def slow(x, i, clean):
        U, y = noise([(str(i), 0)], 16), []
        for t in range(16):
            s = torch.zeros(1, len(x) + len(y), 1); s[:, (len(x) + len(y) - 1 if clean else len(x)):] = float(len(y) > 0)
            h = m.model.layers[1].register_forward_hook(lambda _, __, o: (o[0] + 6 * s * D, *o[1:]) if isinstance(o, tuple) else o + 6 * s * D)
            try: z = int(pick(m(torch.tensor([x + y]), use_cache=False).logits[:, -1], U[:, t])[0])
            finally: h.remove()
            if z == 1: break
            y.append(z)
        return y
    for c in (True, False): assert got[c] == [slow(x, i, c) for i, x in enumerate(Xs)]
    assert got[True] != got[False] and got[False] == old(m, m.model.layers, Tok(), Xs, [(str(i), 0) for i in range(3)], layer=1, D=D, control=Controller([6.] * 3, 6.), n=16, eos={1})[0]


def test_building_on_a_request():
    """a stand-in for the model: the answer says its own degree, the reader believes it"""
    from causal import options as o

    class Bench:
        set = {c: dict(layer=3, low=-4., high=5., slope=.5) for c in ("happiness",)}; pushed = []
        def body(self, d): return d["text"]
        def row(self, d, seed=0, method="none", target=None, body=None, **k): return dict(id=d["id"], concept=d["concept"], seed=seed, method=method, target=target, body=body, source_text=d["text"], **k)
        def go(self, rows):
            for r in rows:
                r["text"] = str({"asked, best of 8": r["seed"], "asked again": 8 if r["target"] == 8 else 0}.get(r["method"], 4))
                if r.get("ctl"): self.pushed.append(r)
    b = Bench(); D = [dict(id=i, concept="happiness", text=f"source {i}") for i in range(3)]; ask = {1: 0., 4.5: 4., 8: 9.}; first = o.said(b, D, "asked, calibrated", lambda d: list(ask.items()), "asked"); R = o.onward(b, "happiness", D, ask, first, read=lambda b, c, rows: [float(r["text"]) for r in rows]); by = lambda m: {(r["id"], r["target"]): r for r in R if r["method"] == m}
    assert len(R) == 27 and all(len(by(m)) == 9 for m in ("asked and corrected", "asked, best of 8", "asked again"))
    assert all(r["method"] == "asked and corrected" and r["ctl"]["ff"] == 0 and r["ctl"]["u0"] == 0 and r["ctl"]["slope"] == .5 and (r["ctl"]["low"], r["ctl"]["cap"]) == (-4., 5.) for r in b.pushed) and len(b.pushed) == 9
    assert [by("asked, best of 8")[0, t]["text"] for t in (1, 4.5, 8)] == ["2", "4", "8"]
    A = by("asked again"); assert A[0, 4.5]["tries"] == 1 and A[0, 8]["tries"] == 2 and A[0, 8]["text"] == "8" and "The reader answered 4.0" in A[0, 8]["body"] and A[0, 1]["text"] == "0" and all(r["method"] == "asked, calibrated" for r in first)


def test_confirm_rule_and_pairs():
    from causal import confirm as k
    T = {"asked, calibrated": dict(mean_error=2.4, damage=.9), "asked, best of 8": dict(mean_error=2.1, damage=1.0), "contrast": dict(mean_error=1.5, damage=1.3), "verdict": dict(mean_error=.1, damage=.1), "luckiest of 16 (no method)": dict(mean_error=.2, damage=None), "curve+start, soft gate": dict(mean_error=.3, damage=.5)}
    assert k.pick(T) == "asked, best of 8"                 # the contrast does too much damage, the verdict serves one concept, the luckiest is no method, the controller is not among the candidates
    T["asked, best of 8"]["mean_error"] = 2.5; assert k.pick(T) == "asked, calibrated"
    M = {"a": {(c, i, t): (1. + .01 * i, None, 1.) for c in "xy" for i in range(20) for t in (1, 8)}, "b": {(c, i, t): (2. + .01 * i, None, 0.) for c in "xy" for i in range(20) for t in (1, 8)}}; d = k.paired(M, "a", "b", 0)
    assert abs(d["mean"] + 1) < 1e-9 and abs(d["low"] + 1) < 1e-9 and d["sources"] == 40 and k.paired(M, "a", "b", 1) is None


def test_written_letters_are_scored_in_gaps():
    from causal.written import score
    D = np.zeros((20, 5)); D[:, 1] = 3.; D[:, 3] = -1.; D[0, 0] = np.nan; r = score(D, 1, 6., B=50)
    assert abs(r["moved"]["mean"] - .5) < 1e-9 and abs(r["leak"]["mean"] - .25) < 1e-9 and abs(r["worst"]["mean"] - 1) < 1e-9 and r["leak"]["lo"] <= .25 <= r["leak"]["hi"] + 1e-9
    from causal.written import auc
    assert auc(np.array([1., 2., 3., 4.]), np.array([0, 0, 1, 1])) == 1 and auc(np.ones(4), np.array([0, 1, 0, 1])) == .5


def test_edits_for_a_part_of_a_step():
    """on a ring of states that really turns, single steps repeated land where the edit for the whole step lands; the mean displacement goes nowhere"""
    from types import SimpleNamespace
    from causal.halfway import maker
    g = torch.Generator().manual_seed(0); V = 12; Q = torch.linalg.qr(torch.randn(32, 32, generator=g))[0]; a = torch.arange(V) * 2 * np.pi / V
    ring = (torch.stack([a.cos(), a.sin()], 1) * 5) @ Q[:2]; H = ring[None, :, None] + .01 * torch.randn(20, V, 2, 32, generator=g); make = maker(H, V, SimpleNamespace(cyclic=True), {})
    far = lambda e, s: float((e(H[:, :, 1].flatten(0, 1), s) - ring.roll(-s, 0).repeat(20, 1)).norm(dim=1).mean())
    for s in (1, 2, 3, -3): assert far(make("steps", 1, 4), s) < .5 and far(make("own", 1, 4), s) < .5
    assert far(make("vector", 1, 1), 1) > 2 and far(make("scaled", 1, 4), 1) > .3


def test_steps_in_written_text_are_scored():
    from causal.steps_written import named, table
    from shapes.concepts import BY_NAME
    M = BY_NAME["month"].values; assert named("In May, not in Mayfair.", M) == {4}; assert named("She swims on Tuesdays.", BY_NAME["weekday"].values) == {BY_NAME["weekday"].values.index("Tuesday")}
    row = lambda k, s, v, t, c="month": dict(concept=c, task="again", kind=k, step=s, sentence=0, value=v, source="Anna from Paris was born in", text=t); R = [row("none", None, v, f"Anna from Paris, {M[v]}") for v in range(12)] + [row("steps", 1, 0, "Anna from Paris, February"), row("steps", 1, 1, "Anna, February")]
    x = table(R, lambda r: named(r["text"], M), 20)["steps"]["+1"]; assert x["score"] == .5 and x["n"] == 2
    R = [row("none", None, v, str(v), "quality") for v in range(8)] + [row("steps", 3, 0, "3", "quality"), row("vector", 3, 0, "0", "quality"), row("scaled", 3, 0, "6", "quality")]
    x = table(R, lambda r: float(r["text"]), 20); assert x["steps"]["+3"]["score"] == 1 and x["vector"]["+3"]["score"] == 0 and x["scaled"]["+3"]["score"] == 0
