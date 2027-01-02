"""Memories taken apart and put together: on a tiny random model in float32, where a right splice is exact."""
from types import SimpleNamespace as NS
import pytest, torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="phase 3 runs on the card")


@pytest.fixture(scope="module")
def batch():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import core
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=20, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)).cuda().float().eval(); g = torch.Generator().manual_seed(1)
    L = [9, 12, 7]; P = {k: [torch.randint(5, 97, (n,), generator=g).tolist() for n in L] for k in ("s",)}; P["t"] = [x[:4] + [90 + j] + x[5:] for j, x in enumerate(P["s"])]; P["same"] = [x[:4] + [80 + j] + x[5:] for j, x in enumerate(P["s"])]
    rows = [dict(i=i, a="a", b="b", s=("s", i), t=("t", i), same=("same", i), way=1 if i % 2 else -1) for i in range(3)]
    b = NS(m=m, E=lambda s: [1, 2] if s == "head" else [3], lab=NS(head="head", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=96, decode=str), prompt=lambda r, w, task: (P[w[0]][w[1]], 4), w=NS(W=[("t", 0), ("t", 1), ("t", 2)]), M=torch.randn(3, 32, generator=g).cuda(), D=torch.randn(32, generator=g).cuda(), pid=torch.arange(10, 20).cuda(), pv=torch.linspace(-2, 2, 10).cuda())
    B = core.Batch(b, rows, "x"); Y = torch.randint(5, 95, (3, 14), generator=g).cuda(); return core, B, Y


def plain(B, prompt, Y, upto):
    x = torch.cat([B.x[prompt], Y[:, :upto]], 1); m = torch.cat([B.mask, torch.ones_like(Y[:, :upto])], 1)
    with torch.inference_mode(): return B.b.m(x, attention_mask=m, position_ids=B.positions(x.shape[1])).logits


def test_same_memory_put_together_is_a_plain_pass(batch):
    _, B, Y = batch; T = 6
    for k in ("clean", "word"): M = B.memory(k, Y); assert torch.allclose(B.read(B.join([(M, M, None)], T), T, Y[:, T - 1:T + 3]), plain(B, k, Y, T + 3)[:, B.w + T - 1:], atol=2e-4)


def test_the_mixed_memory_differs_from_both(batch):
    _, B, Y = batch; T = 6; c, e = B.memory("clean", Y), B.memory("word", Y); lo = lambda P, G: B.read(B.join([(P, G, None)], T), T, Y[:, T - 1:T])
    assert (lo(c, e) - lo(c, c)).abs().max() > 1e-4 and (lo(e, c) - lo(e, e)).abs().max() > 1e-4 and (lo(c, e) - lo(e, e)).abs().max() > 1e-4


def test_entries_at_and_behind_the_word_make_up_the_whole_prompt(batch):
    _, B, Y = batch; T = 6; c, e = B.memory("clean", Y), B.memory("word", Y); col = torch.arange(B.w, device=0)[None].expand(B.n, -1); z = Y[:, T - 1:T]
    a = B.read(B.join([(c, c, (e, col >= B.p[:, None]))], T), T, z); assert torch.allclose(a, B.read(B.join([(e, c, None)], T), T, z), atol=2e-4)       # before the word the two memories are the same


def test_stacked_conditions_are_the_single_ones(batch):
    _, B, Y = batch; T = 6; c, e = B.memory("clean", Y), B.memory("word", Y); z = Y[:, T - 1:T + 1]; gone = torch.tensor([False] * 3 + [True] * 3, device=0); two = B.tile(2).read(B.join([(c, e, None), (c, e, None)], T), T, z.repeat(2, 1), gone)
    assert torch.allclose(two[:3], B.read(B.join([(c, e, None)], T), T, z), atol=2e-4) and torch.allclose(two[3:], B.read(B.join([(c, e, None)], T), T, z, True), atol=2e-4) and (two[:3] - two[3:]).abs().max() > 1e-4


def test_a_hidden_prompt_cannot_be_read(batch):
    _, B, Y = batch; T = 6; c, e = B.memory("clean", Y), B.memory("word", Y); z = Y[:, T - 1:T]; assert torch.allclose(B.read(B.join([(c, c, None)], T), T, z, True), B.read(B.join([(e, c, None)], T), T, z, True), atol=2e-4)


def test_writing_on_from_a_memory_is_writing_on(batch):
    _, B, Y = batch; whole = B.write(1, C=None, prompt="clean"); assert whole.shape == (3, 1); T = 5; M = B.memory("clean", Y); a = B.write(4, C=B.join([(M, M, None)], T), T=T, last=Y[:, T - 1], seed=3); b = B.tile(2).write(4, C=B.join([(M, M, None)] * 2, T), T=T, last=Y[:, T - 1].repeat(2), seed=3, same=2); assert torch.equal(a, b[:3]) and torch.equal(a, b[3:])


def test_the_source_write_leaves_the_entries_before_the_word_alone(batch):
    core, B, Y = batch; c, s = B.memory("clean", Y), B.memory("clean", Y, source=True); col = B.p.min()
    assert all(torch.equal(a[0][:, :, :col], b[0][:, :, :col]) for a, b in zip(c, s)) and not torch.equal(c[core.SRC + 1][0], s[core.SRC + 1][0]) and torch.equal(c[core.SRC][0], s[core.SRC][0])


def test_oracle_swap_is_exact():
    """entries of the whole prompt from the other version = that version read openly; no entries = no change; layers and places that are not named stay"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import oracle
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=400, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)).cuda().float().eval(); ids = {}
    E = lambda s: [5 + ids.setdefault(w, len(ids)) % 390 for w in s.split()] or [4]; b = NS(m=m, E=E, lab=NS(head="system line", end=" end now", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=399)); B = oracle.Events(b, oracle.rows(6)); K = {k: B.record(k) for k in ("sentence", "other")}; C = B.conditions(K, True); f = {c: B.under(v, B.first) for c, v in C.items()}
    assert torch.allclose(f["everything (check)"], f["sentence"], atol=2e-4) and not torch.allclose(f["event"], f["none"], atol=1e-4) and not torch.allclose(f["event"], f["sentence"], atol=1e-4)
    assert torch.allclose(B.under(("none", (K["sentence"], B.at["event"] & False)), B.first), f["none"], atol=1e-6) and torch.allclose(B.first("none"), f["none"], atol=1e-6)


def test_motive_transplant_is_exact():
    """Y6: the donor put together in the recipient's tokens = the donor read openly, also with motives of unequal length; no entries = no change; a region leaves the others alone"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import motive
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=900, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)).cuda().float().eval(); ids = {}
    E = lambda s: [5 + ids.setdefault(w, len(ids)) % 890 for w in s.replace(".", " . ").split()] or [4]; b = NS(m=m, E=E, lab=NS(head="system line", end=" end now", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=899, decode=str)); motive.KEEP = (0, 1); B = motive.Story(b, motive.rows(1)[:10], "{a} felt"); K = {k: B.record(k) for k in ("none", "other", "for", "against")}; C = B.arms(K, True); f = {c: B.under(v, B.first) for c, v in C.items()}
    for d in ("for", "against"):
        assert torch.allclose(f[f"check|{d}"], f[f"visible|{d}"], atol=3e-4) and not torch.allclose(f[f"outcome|{d}"], f["none|"], atol=1e-4)
    assert torch.allclose(B.under(("none", None, K["for"], B.behind & False), B.first), f["none|"], atol=1e-6) and torch.allclose(B.under(("none", None, K["none"], B.behind), B.first), f["none|"], atol=1e-4)
    # left padding and column positions change nothing: each row by itself, from position 0
    for j in (0, 3): x = B.x["for"][j][B.m["for"][j] == 1][None]; assert torch.allclose(m(x).logits[0, -1].float(), f["visible|for"][j], atol=3e-4)


def test_graft_of_its_own_five_entries_is_the_visible_sentence():
    """Y8: the five entries taken from the version with the sentence and put into the neutral one = the sentence read openly (the name before them is the same in both)"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import graft, motive
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=900, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)).cuda().float().eval(); ids = {}
    E = lambda s: [5 + ids.setdefault(w, len(ids)) % 890 for w in s.replace(".", " . ").split()] or [4]; b = NS(m=m, E=E, lab=NS(head="system line", end=" end now", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=899, decode=str)); B = graft.Graft(b, motive.rows(1)[:10]); own = {q: B.take(q) for q in ("other", "for", "against")}; C = B.arms(own, own, own); f = {c: B.under(v, B.first) for c, v in C.items()}
    for d in ("for", "against"): assert torch.allclose(f[f"check, own five|{d}"], f[f"visible|{d}"], atol=3e-4) and not torch.allclose(f[f"visible|{d}"], f["none|"], atol=1e-4) and not torch.allclose(f[f"mean, last 2|{d}"], f[f"visible|{d}"], atol=1e-5)


def test_exact_donor_token_by_token_is_the_region_transplant():
    """Y9: own entries + (donor - own) at the aligned tokens = the transplant of that region in Y6"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import average, motive
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=900, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)).cuda().float().eval(); ids = {}
    E = lambda s: [5 + ids.setdefault(w, len(ids)) % 890 for w in s.replace(".", " . ").split()] or [4]; b = NS(m=m, E=E, lab=NS(head="system line", end=" end now", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=899, decode=str)); R = motive.rows(1); [r.update(after=[average.SAME, r["after"][1]]) for r in R]; B = average.Aligned(b, R); T = {q: B.take(q) for q in ("none", "other", "for", "against")}; k, w = (torch.tensor([r[q] for r in R], device=0) for q in ("k", "well")); C = average.donors(T, k, w, len(R)); K = {q: B.record(q) for q in ("none", "other", "for", "against")}; S = B.arms(K)
    for d in ("for", "against"): x = B.under(S[f"stop, aftermath|{d}"], B.first); assert torch.allclose(B.run(C[f"exact|{d}"], B.first), x, atol=3e-4) and not torch.allclose(B.run(C[f"mean of the cell|{d}"], B.first), x, atol=1e-4)


def test_fixed_edit_adds_exactly_what_it_is_told():
    """Y11: adding (donor - own) at the eight tokens = the exact donor there; adding nothing = no change"""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from phase3 import average, feeling, motive
    torch.manual_seed(0); m = Qwen2ForCausalLM(Qwen2Config(vocab_size=900, hidden_size=32, intermediate_size=64, num_hidden_layers=18, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)).cuda().float().eval(); ids = {}
    E = lambda s: [5 + ids.setdefault(w, len(ids)) % 890 for w in s.replace(".", " . ").split()] or [4]; b = NS(m=m, E=E, lab=NS(head="system line", end=" end now", L=m.model.layers), tok=NS(pad_token_id=0, eos_token_id=899, decode=str)); R = motive.rows(1); [r.update(after=[average.SAME, r["after"][1]]) for r in R]; B = feeling.Edit(b, R); (n, s), (f, _) = B.both("none"), B.both("for"); x = B.run(("none", f), B.first)
    assert torch.allclose(B.edit(("none", f - n, None), B.first), x, atol=5e-4) and torch.allclose(B.edit(("none", 0 * n, 0 * s), B.first), B.first("none"), atol=1e-5) and not torch.allclose(x, B.first("none"), atol=1e-4)
    V, S, X = feeling.fixed(b, 48, 61); assert V.shape == n.shape[1:] and S.shape == s.shape[1:] and torch.allclose(V.norm(dim=-1), X.norm(dim=-1), rtol=1e-3)
