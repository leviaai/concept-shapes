"""behave/: the controller and the loop that writes, with known writers, mock readers and a tiny random model. CPU only."""
import json, math
import numpy as np, pytest, torch
from behave.control import Controller, Curve, Resets, StartCurve, correction, pav

K = dict(threshold=0., deadband=.5, ridge=.25, cap=4., remaining=10.)


def test_correction():
    assert correction(5, 2, 1, 1, **K) == pytest.approx(3 / 1.25) and correction(2, 5, 1, 1, **K) == pytest.approx(-3 / 1.25)
    assert correction(5, 2, -1, 1, **K) == 0 and correction(5, 4.6, 1, 1, **K) == 0 and correction(5, 2, 1, 0, **K) == 0 and correction(5, 2, 1, -1, **K) == 0          # gate shut, dead zone, no slope, wrong sign
    assert correction(9, 0, 1, .5, **K) == 4 and correction(9, 0, 1, .5, **{**K, "remaining": 1.}) == 1 and correction(9, 0, 1, 1, **{**K, "remaining": 0.}) == 0 and correction(float("nan"), 0, 1, 1, **K) == 0


def test_many_rows_at_once_do_what_one_does():
    r = np.random.default_rng(0); n = 200; t, y, rel, g = r.uniform(0, 9, n), r.uniform(0, 9, n), r.normal(size=n), r.uniform(.2, 2, n); c = Controller(t, 0., ff=0., slope=g, deadband=.5, ridge=.25, cap=4., budget=3., prior=0., least=0)
    u = c.step(torch.tensor(y).float(), torch.full((n,), 10.), torch.tensor(rel).float(), torch.tensor(rel >= 0)); want = [correction(a, b, c_, d, threshold=0., deadband=.5, ridge=.25, cap=4., remaining=3.) for a, b, c_, d in zip(t, y, rel, g)]; assert torch.allclose(u, torch.tensor(want).float(), atol=1e-4)


def test_target_budget_and_gate():
    c = Controller([5., 5., 5.], [2., 2., 2.], budget=[3., math.inf, math.inf]); one = torch.ones(3); nan = one * math.nan
    U = torch.stack([c.step(nan, one * i, one, torch.tensor([True, True, False])) for i in range(4)]); assert U[:, 0].abs().sum() == 3 and (U[:, 1] == 2).all() and (U[:, 2] == 0).all() and (c.target == 5).all()
    a, b = (Controller([5.], [2.], slope=s, stop=p) for s, p in ((None, 0.), (1., 1.))); g = torch.ones(1, dtype=torch.bool); assert a.step(torch.tensor([5.1]), torch.tensor([20.]), torch.ones(1), g) == 2 and b.step(torch.tensor([5.1]), torch.tensor([20.]), torch.ones(1), g) == 0      # inside the dead zone it stops
    assert b.step(torch.tensor([5.1]), torch.tensor([2.]), torch.ones(1), g) == 2          # too little text to know: the plan
    c = Controller([5., 5.], [9., -9.], cap=6., low=-4.); assert c.step(nan[:2], one[:2], one[:2], torch.ones(2, dtype=torch.bool)).tolist() == [6., -4.]          # the safe range is not the same on both sides
    with pytest.raises(ValueError): Controller([5.], [0.], cap=-1.)
    with pytest.raises(ValueError): Controller([5.], [0.], low=1.)


def test_feedback_reaches_a_target_that_the_plan_misses():
    """a known writer: every token adds its strength times a gain that differs from row to row; the plan knows only the mean gain"""
    g = torch.linspace(.5, 1.5, 11); t = torch.full((11,), 6.); err = {}
    for name, k in (("open", dict()), ("feedback", dict(slope=1., prior=5., deadband=.25))):
        c = Controller(t, 3., cap=8., **k); y = torch.zeros(11)
        for i in range(60): u = c.step(3 + y / max(i, 1), torch.full((11,), float(i)), torch.ones(11), torch.ones(11, dtype=torch.bool)); y += g * u
        err[name] = 3 + y / 60 - t
    steady = (3 + g * (3 + .8 * 6)) / (1 + .8 * g) - 6          # where y = 3 + g (3 + .8 (6 - y)) settles; .8 = slope / (slope^2 + ridge). A proportional step never removes the whole error
    assert ((err["feedback"] - steady).abs() < .3).all() and (err["feedback"].abs() <= err["open"].abs() + 1e-3).all() and err["feedback"].abs().mean() < .7 * err["open"].abs().mean(), err


def test_curves():
    u = np.repeat(np.arange(-4, 5.), 20); r = np.random.default_rng(0); s = np.tile(np.linspace(1, 8, 20), 9); y = np.clip(4.5 + u + .5 * (s - 4.5) * (1 - np.abs(u) / 4) + .2 * r.normal(size=len(u)), 0, 9); a, b = Curve(u, y), StartCurve(u, y, s)
    assert abs(a(0) - 4.5) < .5 and abs(a.inverse(6.5)[0] - 2) < .4 and a.inverse(6.5)[1] and a.slope() > .7 and np.abs(b.predict(0., 8.) - 6.25) < .5 < abs(a(0.) - 6.25) and b.inverse(6.5, 8.)[0] < a.inverse(6.5)[0]
    f = Curve([-1, 0, 1], [4, 4, 4]); assert f.inverse(8) == (0., False) and f.slope() == 0 and Curve([0, 1, 2], [3, 2, 5]).inversions == 1          # flat: nothing to gain, so no push and "not supported"
    assert np.allclose(pav([0, 1, 2], [3, 2, 5])[1], [2.5, 2.5, 5]) and b.predict(0., None) == a(0.)


@pytest.mark.parametrize("before, piece, new", [("It rained.", " Then", True), ("It cost 3.", "5", False), ("He met Dr.", " Smith", False), ("e.g.", " this", False), ('"Go!"', " she", True), ("Title\n", "It", True), ("a word", " more", False), ("", "It", False), ("Really?", " Yes", True), ("It is 5 p.m.", " and", False)])
def test_sentence_starts(before, piece, new): assert Resets.starts(before, piece) == new


# ---- the loop, on a tiny random model

@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).eval().float()

    class Tok:
        pad_token_id, eos_token_id = 0, 1

        def decode(self, t): return {2: ".", 3: "?", 4: "\n"}.get(t[0], f" w{t[0]}")
    return m, m.model.layers, Tok()


X = [[5, 6, 7, 8], [9, 10], [11, 12, 13, 14, 15, 16, 17], [20]]; D = torch.randn(32, generator=torch.Generator().manual_seed(0)); CON = lambda u=2., n=4, **k: Controller([6.] * n, u, **k)
SCORE, READ = (lambda h: h[:, 0]), (lambda h: 4.5 + 3 * torch.tanh(h[:, 1]))


def go(tiny, rows=(0, 1, 2, 3), **k):
    from behave.write import write
    return write(*tiny, [X[i] for i in rows], [("key", i) for i in rows], n=k.pop("n", 24), **k)


def test_nothing_done_changes_nothing(tiny):
    from behave.write import Gate
    base = go(tiny)[0]; assert go(tiny, layer=2, D=D, read=READ, control=CON(0.))[0] == base and go(tiny, layer=2, D=D)[0] == base          # strength 0, no controller
    assert go(tiny, layer=2, D=D, gate=Gate(SCORE, 1e6), control=CON())[0] == base and go(tiny, layer=2, D=D, control=CON(budget=0.))[0] == base and go(tiny, layer=2, D=D, control=CON(cap=0.))[0] == base          # gate shut, no budget, no cap
    assert go(tiny, layer=2, D=D, control=CON(20.))[0] != base


def test_padding_and_company_do_not_matter(tiny):
    k = dict(layer=2, D=D, read=READ); all_ = go(tiny, control=CON(slope=1.), **k)[0]
    for i in range(4): assert go(tiny, (i,), control=CON(slope=1., n=1), **k)[0] == [all_[i]]


def test_cache_and_no_cache_agree(tiny):
    k = dict(layer=2, D=D, read=READ, gate_layer=1, read_layer=0); a, b = (go(tiny, control=CON(3., slope=1., budget=30.), cache=c, trace=True, **k) for c in (True, False)); assert a[0] == b[0]
    for p, q in zip(a[1], b[1]): assert np.allclose(p["trace"]["u"], q["trace"]["u"], atol=.02) and np.allclose(p["trace"]["y"], q["trace"]["y"], atol=.02)


def test_no_look_ahead(tiny):
    """the first tokens are the same however long the answer may become; the first token is written before any edit"""
    k = dict(layer=2, D=D, read=READ); a, b = (go(tiny, n=m, control=CON(8., slope=1.), **k)[0] for m in (8, 20)); assert all(q[:len(p)] == p for p, q in zip(a, b)); base = go(tiny, n=1)[0]; assert [t[:1] for t in b] == base


def test_reader_and_detector_see_the_text_not_the_edit(tiny):
    """a huge edit that is taken back before it can change a token: readings are those of the plain text"""
    from behave.write import write
    k = dict(layer=2, D=D, read=READ, gate_layer=2, trace=True); a = go(tiny, control=CON(0.), **k); b = go(tiny, n=2, control=CON(50.), **k); assert all(abs(p["trace"]["y"][0] - q["trace"]["y"][0]) < 1e-5 for p, q in zip(a[1], b[1]))
    with pytest.raises(ValueError): go(tiny, layer=1, D=D, read_layer=2, control=CON())


def test_ends_budget_and_masks(tiny):
    Y, I = go(tiny, n=60, layer=2, D=D, control=CON(4., budget=10.)); assert all(i["spent"] <= 10 + 1e-4 for i in I) and all(1 not in y and len(y) == i["tokens"] for y, i in zip(Y, I))
    M = torch.zeros(4, 24, dtype=torch.bool); M[:, 3] = True; Y, I = go(tiny, layer=2, D=D, control=CON(4.), mode=[2, 2, 1, 0], mask=M, trace=True); assert [sum(v != 0 for v in i["trace"]["u"]) for i in I[:2]] == [int(i["tokens"] > 3) for i in I[:2]] and any(i["tokens"] > 3 for i in I[:2]) and all(v == 4 for v in I[2]["trace"]["u"])


def test_length_bins_and_sentence_resets(tiny):
    from behave.write import BINS, Gate
    g = Gate(lambda h: h[:, 0], torch.arange(6.)); assert g(torch.zeros(7, 2), torch.tensor([1., 2., 3., 4., 5., 9., 40.])).tolist() == [0, -1, -2, -2, -3, -4, -5]
    h = Gate(lambda h: h[:, 0], torch.arange(6.), hold=5); assert h(torch.zeros(2, 2), torch.tensor([2., 6.]), torch.ones(2, 2), torch.tensor([20., 20.])).tolist() == [1 - 5, -3] and h(torch.zeros(1, 2), torch.tensor([2.]), torch.ones(1, 2), torch.tensor([2.])).tolist() == [-1]          # a young sentence leans on the whole answer, a young answer on nothing
    from behave.write import write; n = []
    class Spy:
        def __call__(self, mean, k, *_): n.append(k.clone()); return torch.ones(len(k))
    write(*tiny[:2], tiny[2], [X[0]], ["k"], layer=2, D=D, gate=Spy(), control=CON(n=1), n=60); Y = write(*tiny[:2], tiny[2], [X[0]], ["k"], layer=2, D=D, control=CON(n=1), n=60)[0][0]; want, k, t = [], 0, ""
    for v in Y[:len(n)]: p = tiny[2].decode([v]); k = 1 if Resets.starts(t, p) else k + 1; t += p; want.append(k)
    assert [int(v) for v in torch.cat(n)][:len(want)] == want and 1 in want[1:]


def test_common_random_numbers():
    from behave.write import noise, pick
    a = noise([("s", 0), ("s", 1), ("s", 0)], 50); assert torch.equal(a[0], a[2]) and not torch.equal(a[0], a[1]); L = torch.randn(4000, 300, generator=torch.Generator().manual_seed(0))[:1].expand(4000, 300); z = pick(L, torch.rand(4000, generator=torch.Generator().manual_seed(1)), 1., 1.); p = L[0].softmax(-1); assert abs((z == p.argmax()).float().mean() - p.max()) < .02


def test_manifest():
    """splits share no source and no wording; targets held back for the final run are named"""
    import json
    from behave.items import HERE, CONTRACT
    M = json.load(open(f"{HERE}/behave/manifest.json"))
    for key in ("sha", "family"):
        where = {}
        for d in M["items"]: assert where.setdefault(d[key], d["split"]) == d["split"]
    asks = [a for c in M["families"].values() for f in c.values() for a in f]; assert all(len(set(a for f in c.values() for a in f)) == sum(map(len, c.values())) for c in M["families"].values()) and set(M["contract"]["used_in_development"]) < set(M["contract"]["targets"]) and M["contract"] == json.loads(json.dumps(CONTRACT)) and len({d["id"] for d in M["items"]}) == len(M["items"])


def test_reading_plan_looks_at_the_design_only():
    from behave.judge import wanted
    R = [dict(id=f"x{i}", concept="happiness", method=m, layer=l, u=u, seed=s, text="") for i in range(9) for m, l, u, s in [("none", 5, None, 0), ("none", 5, None, 1)] + [("push", l, u, 0) for l in (1, 2, 3, 4, 5, 6) for u in (-4, 4)]]; W = wanted("a/pilot.jsonl", R)
    assert sum(r["method"] == "none" for r in W) == 18 and {r["layer"] for r in W if r["method"] == "push"} == {2, 3, 4} and {r["id"] for r in W if r["_full"]} == {f"x{i}" for i in range(6)} and all(not r["_full"] for r in wanted("a/calibrate.jsonl", R)) and sum(r["_full"] for r in wanted("a/final.jsonl", R) if r["method"] == "none") == 10
    F = [dict(id=f"x{i}", concept="happiness", method=m, seed=s) for i in range(8) for m in ("none", "curve", "fixed") for s in (0, 1) if m != "fixed" or (i % 2 == 0 and s == 0)]; W = wanted("Qwen2.5-7B/final.jsonl", F); n = lambda m: sum(r["_full"] for r in W if r["method"] == m); assert (n("none"), n("curve"), n("fixed")) == (16, 8, 2) and {r["id"] for r in W if r["_full"] and r["method"] == "fixed"} == {"x0", "x4"}
    G = [dict(id=f"x{i}", concept="happiness", method=m, u=u, seed=0) for i in range(12) for m, u in [("none", 0), ("curve", 3), ("curve", 4), ("gate always", 3)]]; assert sum(r["_full"] for r in wanted("a/calibrate.jsonl", G)) == 30 and not any(r["_full"] for r in wanted("a/calibrate.jsonl", G) if r["u"] == 4)


def test_usable_strengths_reach_the_limit():
    from behave.control import usable
    U = [-8, -6, -4, -2, 0, 2, 4, 6, 8]; assert usable(U, -4, 4) == [-4, -2, 0, 2, 4] and usable(U, -5, 4.1) == [-6, -4, -2, 0, 2, 4, 6] and usable(U, -20, 20) == U


def test_limits_behind_the_gate(tmp_path, monkeypatch):
    from behave import fit
    q = lambda i, u, y, kept: dict(id=i, concept=c, seed=0, method="none" if u == 0 else "curve", u=u, y=y, others=dict(a=5), english=9, kept=kept, wrong=0, copy=True); R = []; (tmp_path / "s.json").write_text(json.dumps({c: dict(low=-4., high=4.) for c in fit.CONCEPTS}))
    for c in fit.CONCEPTS: R += [r for i in "ab" for r in (q(i, 0, 5, 9), q(i, 4., 6, 9), q(i, 8., 8, 0), q(i, -4., 4, 9), q(i, -8., 2, 9))]
    (tmp_path / "layers.json").write_text(json.dumps({c: dict(damage_of_another_seed=.5) for c in fit.CONCEPTS})); monkeypatch.setattr(fit, "rated", lambda m, s: R); monkeypatch.setattr(fit, "folder", lambda m, k="data": str(tmp_path)); monkeypatch.setattr(fit, "settings", lambda m: str(tmp_path / "s.json")); fit.stretch("x")
    s = json.loads((tmp_path / "s.json").read_text())["happiness"]; assert s["always"] == [-4, 4] and s["low"] == -8 and s["high"] == pytest.approx(4 + 4 * 1.75 / 3, abs=.01)          # damage 0 -> 3 points between 4 and 8, limit 1.75


def test_damage_and_joint_success():
    from behave.fit import damage, joint
    b = dict(y=4, others=dict(a=5, b=5, c=-1), kept=8, wrong=0, english=9); r = dict(b, y=7, target=8); assert damage(r, b) == pytest.approx(1 / 3) and joint(r, b)
    assert damage(dict(r, others=dict(a=8, b=5, c=-1)), b) == pytest.approx((1 + 0 + 1) / 3) and not joint(dict(r, others=dict(a=8, b=5, c=-1)), b)
    assert not joint(dict(r, y=-1), b) and not joint(dict(r, y=None), b) and not joint(dict(r, kept=None), b) and not joint(dict(r, wrong=3), b)          # missing evidence is a failure ...
    assert joint(dict(r, others=None), b) is None and damage(dict(r, others=None), b) is None and damage(dict(r, kept=None), b) is None          # ... a question that was never asked is not


def test_second_judge_is_put_on_the_scale_of_the_first():
    from behave.olmo import translate
    M = dict(a=dict(x=[0., 4., 9.], y=[1., 3., 8.], none=.5), kept=dict(x=[0., 9.], y=[2., 9.])); assert translate(M, "a", (4., .1)) == 3 and translate(M, "a", (4., .9)) == -1 and translate(M, "a", (6.5, 0.)) == 5.5 and translate(M, "kept", (9., .99)) == 9


def test_pairs_are_resampled_by_source():
    from behave.analyse import boot, paired
    R = [dict(concept="happiness", id=f"s{i}", target=t, seed=s, method=m, v=(1. if m == "a" else 0.) + 5 * i) for i in range(8) for t in (1, 8) for s in (0, 1) for m in "ab"]; D = paired(R, "a", "b", lambda r: r["v"]); assert list(D) == ["happiness"] and D["happiness"] == [1.] * 8          # differences between sources cancel
    o = boot(dict(x=[1., 1., 1.], y=[0., 0., 0.])); assert o["mean"] == .5 and o["lo"] == o["hi"] == .5 and o["sources"] == 6


def test_safe_range_is_the_first_crossing():
    from behave.fit import at, safe
    q = lambda y, d, e=9: dict(y=y, damage=d, english=e); P = {-8: q(1, 1), -4: q(3, 3), 4: q(6, 1), 8: q(8, 3)}
    assert safe(P, 1, 1) == 4 + 4 * 1.25 / 2 and safe(P, 1, -1) == round(-4 * 1.25 / 2, 2)          # beyond a crossing nothing is safe, even if it looks good again
    assert safe({4: q(6, 1), 8: q(8, 1)}, 1, 1) == 8 and safe({4: q(6, 1), 8: q(8, 1, 5)}, 1, 1) == 6 and safe({}, 1, 1) == 0
    assert at(P, 5, 0) == 5 and at(P, 5, 2) == 5.5 and at(P, 5, -6) == 2
