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
