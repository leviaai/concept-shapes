"""The machinery of phase 2, on made-up data (CPU)."""
import torch
from phase2.degree import Kernel, Plane
from phase2.emotion import KINDS, Map, maps, reader
from phase2.events import AFTER, EVENTS, SPLIT
from phase2.locate import NEW, rivals, texts
from shapes.steer import NAMES

D = torch.float64


def cloud(n=90, width=40, seed=0): g = torch.Generator().manual_seed(seed); return torch.randn(n, 2, generator=g, dtype=D) * 1.5, torch.randn(5, width, generator=g, dtype=D), g


def test_the_right_map_wins_on_words_left_out():
    c, B, g = cloud(); bent = torch.stack([c[:, 0], c[:, 0].abs(), c[:, 1], c[:, 0] ** 2, c[:, 0] * c[:, 1]], 1); new = torch.arange(90) % 3 == 0
    for use, best, worse in (([0, 2], "plane", "line"), ([0, 1], "bend", "plane"), ([0, 2, 3, 4], "square", "plane")):
        M = bent[:, use] @ B[use] + .05 * torch.randn(90, 40, generator=g, dtype=D); e = {k: float(((Map(k, c[~new], M[~new])(c[new]) - M[new]) ** 2).mean()) for k in (best, worse)}; assert e[best] < .2 * e[worse], e
    assert all(len(maps(k, c, c)) == 90 for k in KINDS)


def test_reader_and_transport_land_on_the_target():
    c, B, g = cloud(); M = c @ B[:2]; f = reader(M + .01 * torch.randn(90, 40, generator=g, dtype=D), c, 1e-4); assert float((f(M) - c).abs().max()) < .1
    m = Map("plane", c, M); r = torch.randn(40, generator=g, dtype=D) * .1; h = M[3] + r; assert float((h + m(c[7:8])[0] - m(c[3:4])[0] - (M[7] + r)).abs().max()) < .05          # what the map does not explain stays


def test_plane_and_kernel():
    c, B, _ = cloud(); M = c @ B[:2]; assert float((Plane(c, M, 1e-9)(c) - M).abs().max()) < 1e-5; assert float((Kernel(c, M, .01)(c) - M).abs().max()) < 1e-6


def test_comparing_requests_is_blind_to_the_word_and_the_layout():
    g = torch.Generator().manual_seed(1); w = torch.randn(30, generator=g, dtype=D); owner = torch.randn(30, generator=g, dtype=D); owner *= torch.sign(owner @ w)
    for _ in range(50): word = 100 * torch.randn(30, generator=g, dtype=D); assert (word + owner) @ w > (word - owner) @ w


def test_texts_of_the_benchmark():
    R = texts(6, 1); assert not set(NEW) & set(NAMES)
    for r in R:
        other, there = rivals(r); own = {p[1] for p in r["pieces"] if not isinstance(p, str)}; assert set(other) <= set(NEW), other; assert there == (r["layout"] != "nobody of that name"); assert own <= set(other) | {r["who"]}; assert (r["who"] in own) == (not r["layout"].startswith(("nobody", "named,")))


def test_events():
    assert len(EVENTS) == 40 and sorted(i for v in SPLIT.values() for i in v) == list(range(40)); feel = "happy sad glad angry afraid proud joy delighted upset cried smiled laughed wept".split()
    for e in EVENTS: assert all("{A}" in s for s in (e[0], e[3])) and not any(f" {w}" in " ".join(e).lower() for w in feel), e
    assert all(s.startswith("{A}") for s in AFTER)


def test_start_to_finish_texts_carry_the_answers_they_are_scored_on():
    import re
    from phase2.whole import HOURS, texts
    N, W = ("Alma", "Greta", "Ida", "Bruno", "Hugo", "Ivan"), ["sad", "glad", "calm", "upset"]; R = texts(200, 2, N, W) + texts(240, 3, N, W, more=True); assert len({r["layout"] for r in R}) == 6
    for r in R:
        t = "".join(p if isinstance(p, str) else " " + p[0] for p in r["pieces"]); p, o = r["pair"]
        n = {q: (int(r["numbers"][q][0]), r["numbers"][q][1]) for q in (p, o)}
        assert all(f"{a} {b}" in t for a, b in n.values()) and r["facts"]["sum"][1] == str(sum(a for a, _ in n.values()))
        assert r["facts"]["number"][1] == str(n[p][0]) and r["facts"]["other's number"][1] == str(n[o][0])
        q, a = r["facts"]["who did it"]; assert f"{a} {q[4:q.index('?')]}" in t
        at = {q: HOURS.index(next(m for m in re.search(rf"{q}(?:,|:)? (?:had )?(?:arrived )?at (\w+) with|said {q}, who had arrived at (\w+) with", t).groups() if m)) for q in (p, o)}
        assert r["facts"]["who came first"][1] == min(at, key=at.get)
        if r["target"]: assert r["who"] == p and sum(x[1] == p for x in r["pieces"] if not isinstance(x, str)) == 1
        else: assert r["who"] not in (p, o) and not any(x[1] == r["who"] for x in r["pieces"] if not isinstance(x, str))


def test_confirmation_texts_are_the_frozen_ones_and_share_no_name_with_the_lessons():
    import hashlib, json, os
    import pytest
    from phase2.locate import NEW
    from phase2.locate_new import ALL, HERE, texts
    from shapes.steer import NAMES
    assert not set(ALL) & (set(NAMES) | set(NEW))
    if not os.path.exists(f"{HERE}/data/norms/warriner.csv"): pytest.skip("the word norms are not in the repository")
    s = json.dumps(texts(), ensure_ascii=False); assert hashlib.sha256(s.encode()).hexdigest() == json.load(open(f"{HERE}/phase2/manifest.json"))["locate_confirm"]["sha256"]


def test_exchanging_the_names_changes_who_feels_what_and_nothing_else():
    from phase2.swap import exchange
    r = dict(layout="x", who="Vera", pieces=["Vera met Hugo. Veras was", ["sad", "Vera"], ". Hugo was", ["glad", "Hugo"], "."])
    z = exchange(r, "Vera", "Hugo")
    assert z["pieces"] == ["Hugo met Vera. Veras was", ["sad", "Hugo"], ". Vera was", ["glad", "Vera"], "."] and z["who"] == "Vera"
    assert exchange(z, "Vera", "Hugo") == r


def test_a_bias_for_a_name_drops_out_of_the_difference():
    import numpy as np
    g = np.random.default_rng(0); sign = np.array([1, -1]); wrong = [0, 0]
    for _ in range(500):
        bias, s = g.normal(0, 3), 1 + g.normal(0, .3, 2); d, e = bias + sign * s, bias - sign * s          # the named person feels word 0; in the exchanged text word 1
        wrong[0] += (d > 0).tolist() != [True, False]; wrong[1] += (d - e > 0).tolist() != [True, False]
    assert wrong[0] > 300 and wrong[1] < 5


def test_the_frozen_start_to_finish_texts():
    import json, os
    import pytest
    from phase2.whole import HERE, confirmation, digest
    if not os.path.exists(f"{HERE}/data/norms/warriner.csv"): pytest.skip("the word norms are not in the repository")
    assert digest(confirmation()) == json.load(open(f"{HERE}/phase2/manifest.json"))["whole_confirm"]["sha256"]


def test_quantities_are_counted_word_for_word():
    from phase2.read import quantities
    n = {"Alma": [46, "pencils"], "Noah": [23, "candles"]}
    assert quantities([dict(numbers=n, text="Alma had 46 pencils, Noah 23 candles.")]) == 1
    assert quantities([dict(numbers=n, text="Alma had 146 pencils, Noah 23 candles.")]) == .5
    assert quantities([dict(numbers=n, text="Alma had some pencils.")]) == 0
