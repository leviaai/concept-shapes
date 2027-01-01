"""Mistral 5 Nano (95B) as a WHITE BOX on one card: every state can be read and edited, in prompts too. The engine of QENano is ten times as fast and can only add constant vectors inside answers.
    python -m shapes.nano_model check     -> compares it with the engine (states behind blocks, next words)

The weights (63 GB, as published: bf16, experts in MXFP4) stay in pinned RAM and pass through the card block by block, so ALL prompts go through a block before the next one is loaded. One pass therefore carries many
prompts, and many edited copies of them: a copy starts from the states of the plain run at the block where its edit sits.

A block: a mixer (32 recurrent ones, a gated delta rule with three Householder steps a token; 8 with attention), then a feed-forward part (28 mixtures of experts with a shared one, 4 dense, 8 none).
Three residual streams s_i. A part reads x = norm(sum_i sigmoid(r_i) s_i) and writes s_i <- (1 - .1 sigmoid(-f_i)) s_i + 2 sigmoid(w_i) y. The routed experts read the streams as they were BEFORE the mixer.
Left out against the engine: rounding of the activations to FP8 (the engine does it as the model was trained) and the choice of 2,048 tokens in the attention, which does nothing in shorter texts.
"state behind block b": what the mixer of block b + 1 reads, before its norm. That is what record.py stores and what the published SAEs are trained on. An edit changes it by exactly what it says:
the difference is written into the streams as the block itself writes, divided by the gain of that path."""
import json, os, sys
for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"): os.environ.setdefault(k, "expandable_segments:True")
import torch
from .record import HERE

ENGINE = os.environ.get("NANO_ENGINE") or os.path.join(os.path.dirname(HERE), "QENano-Turbo-3090"); MODEL = os.environ.get("MODEL") or ENGINE + "/models/Mistral-5-Nano"
PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
H, LAT, NEXP, TOP = 3072, 768, 512, 10
MAG = [0., .5, 1., 1.5, 2., 3., 4., 6.]; FP4 = torch.tensor(MAG + [-m for m in MAG])


def blocks():
    b = []
    for i, c in enumerate(PATTERN):
        if c in "M*": b.append([i, c == "*", "", -1])
        else: b[-1][2] = c; b[-1][3] = i if c == "-" else b[-1][0]
    return b


def act(s): return (16 * torch.tanh(s / 16)).clamp_min(0).square()


def rms(x, n, eps=1e-5): x = x.float(); return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * n.float()


def tokenizer():
    sys.path.insert(0, ENGINE + "/server")
    from formats import tekken
    from tokenizers import Tokenizer
    return Tokenizer.from_str(tekken.tokenizer_json(MODEL + "/tekken.json")[0])


class Nano:
    def __init__(self, last=40, pin=True, log=print):
        from safetensors import safe_open
        from concurrent.futures import ThreadPoolExecutor
        import time
        t0 = time.time(); ix = json.load(open(MODEL + "/consolidated.safetensors.index.json"))["weight_map"]; F = {f: safe_open(f"{MODEL}/{f}", "pt") for f in set(ix.values())}; g = lambda k: F[ix[k]].get_tensor(k); sg = lambda k: torch.sigmoid(g(k).float())
        self.P = blocks()[:last]; self.W = []; hold = (lambda t: t.pin_memory()) if pin else (lambda t: t)
        rd = lambda a, n: (sg(a).tolist(), g(n)); wr = lambda a: ((1 - .1 * torch.sigmoid(-g(a + ".writer.discount.retention_logit").float())).tolist(), (2 * sg(a + ".writer.write_logit")).tolist())

        def block(b):
            i, mqa, f, j = b; p = f"layers.{i}."; a = p + "attention."; w = dict(mix=rd(p + "attention_connection.reader.read_logit", p + "attention_norm.weight"), wmix=wr(p + "attention_connection"), m={k: hold(g(a + n)) for k, n in (dict(q="wq.weight", k="wk.weight", v="wv.weight", o="wo.weight") if mqa else dict(q="wq.weight", k="wk.weight", v="wv.weight", o="wo.weight", gate="wo_gate.weight", decay="w_decay.weight", beta="w_beta.weight", A="decay.A_log", dt="decay.dt_bias", qc="q_conv1d.weight", kc="k_conv1d.weight", vc="v_conv1d.weight", on="o_norm.weight")).items()})
            if f:
                q = f"layers.{j}."; w.update(ffn=rd(q + "ffn_connection.reader.read_logit", q + "ffn_norm.weight"), wffn=wr(q + "ffn_connection"))
                if f == "-": w["f"] = {k: hold(g(f"{q}ffn.ffn.{k}.weight")) for k in ("w1", "w2")}
                else:
                    w["sc"] = rd(q + "shortcut_moe_reader.read_logit", q + "shortcut_moe_pre_norm.weight"); w["f"] = {k: hold(g(q + n)) for k, n in dict(w1="shared_experts.w1.weight", w2="shared_experts.w2.weight", gate="gate.weight", down="routed_expert_down_proj.weight", up="routed_expert_up_proj.weight", norm="routed_expert_norm.weight", bias="router_biases").items()}; E = {}
                    for k, r, c in (("w1", 4096, 384), ("w2", 768, 2048)):
                        for n, z in (("weight", c), ("weight_scale", c // 16)):
                            t = torch.empty(NEXP, r, z, dtype=torch.uint8, pin_memory=pin)
                            for e in range(NEXP): t[e] = g(f"{q}experts.{e}.{k}.{n}")
                            E[k + n[6:]] = t
                    w["e"] = E
            return w
        with ThreadPoolExecutor(8) as ex: self.W = list(ex.map(block, self.P))
        self.emb = hold(g("tok_embeddings.weight")); self.head = g("output.weight").cuda(); self.out = rd("wide_residual_readout.read_logit", "norm.weight"); self.lut = FP4[torch.stack([torch.arange(256) & 15, torch.arange(256) >> 4], 1)].cuda().bfloat16()
        self.gain = [sum(r * w for r, w in zip(self.W[b + 1]["mix"][0] if b + 1 < len(self.W) else self.out[0], (x["wffn"] if "wffn" in x else x["wmix"])[1])) for b, x in enumerate(self.W)]
        log(f"Nano: {len(self.P)} blocks in RAM, {time.time() - t0:.0f} s", flush=True)

    # the pieces of a block. x [prompts, time, H], the prompts filled up at their END: nothing looks ahead, so the filling changes nothing
    def mixer(self, x, m, mqa):
        x = x.bfloat16(); B, T, _ = x.shape; most = max(1, 1_000_000 // (T * T))                  # its matrices grow with the square of the length: a few prompts at a time
        if B > most: return torch.cat([self.mixer(y, m, mqa) for y in x.split(most)])
        if mqa: return torch.nn.functional.scaled_dot_product_attention((x @ m["q"].T).view(B, T, 16, 256).transpose(1, 2).float(), (x @ m["k"].T).view(B, 1, T, 256).float().expand(B, 16, T, 256), (x @ m["v"].T).view(B, 1, T, 256).float().expand(B, 16, T, 256), is_causal=True).transpose(1, 2).reshape(B, T, 4096).bfloat16() @ m["o"].T

        def conv(y, w): y = torch.nn.functional.pad(y.float(), (0, 0, 3, 0)); w = w.float(); return torch.nn.functional.silu(sum(y[:, j:j + T] * w[:, j] for j in range(4)))
        q = conv(x @ m["q"].T, m["qc"]).view(B, T, 24, 128).transpose(1, 2); k = conv(x @ m["k"].T, m["kc"]).view(B, T, 24, 3, 128).permute(0, 2, 1, 3, 4).reshape(B, 24, 3 * T, 128); v = conv(x @ m["v"].T, m["vc"]).view(B, T, 24, 3, 64).permute(0, 2, 1, 3, 4).reshape(B, 24, 3 * T, 64)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * 128 ** -.5; k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6); b = torch.sigmoid((x @ m["beta"].T).float()).view(B, T, 24, 3).permute(0, 2, 1, 3).reshape(B, 24, 3 * T, 1)
        g = (-m["A"].float().exp() * torch.nn.functional.softplus((x @ m["decay"].T).float() + m["dt"].float())).cumsum(1).transpose(1, 2); gu = g.repeat_interleave(3, 2)      # log of the decay up to a token, and to each of its three updates
        # all updates at once: S_j = a_j S_(j-1) + u_j k_j', u = b (v - S k). So (I + L) U = b V with L_jl = b_j (g_j / g_l) k_j k_l for l < j, and o_i = sum over the updates up to token i of (g_i / g_l) (q_i k_l) u_l
        D = lambda a: torch.exp((a[..., None] - gu[..., None, :]).clamp(max=0)); L = (b * D(gu) * (k @ k.transpose(2, 3))).tril(-1); L.diagonal(dim1=2, dim2=3).fill_(1); U = torch.linalg.solve_triangular(L, b * v, upper=False, unitriangular=True); del L
        t = torch.arange(T, device=x.device); A = D(g) * (q @ k.transpose(2, 3)) * (t.repeat_interleave(3)[None] <= t[:, None]); o = (A @ U).transpose(1, 2).reshape(B, T, 1536) * torch.nn.functional.silu((x @ m["gate"].T).float())
        o = o.view(B, T, 24, 64); return ((o * torch.rsqrt(o.square().mean(-1, keepdim=True) + 1e-5)).view(B, T, 1536) * m["on"].float()).bfloat16() @ m["o"].T

    def routed(self, x, f, E):
        """x [tokens, H], the real tokens only"""
        x = x.bfloat16(); s = torch.sigmoid((x.float() @ f["gate"].float().T)); ids = (s + f["bias"]).topk(TOP, 1)[1]; w = s.gather(1, ids); w = w / w.sum(1, keepdim=True) * 3.16; lat = x @ f["down"].T; out = torch.zeros(len(x), LAT, device=0)
        order = ids.flatten().argsort(stable=True); row = order // TOP; w = w.flatten()[order].bfloat16()[:, None]; end = torch.bincount(ids.flatten(), minlength=NEXP).cumsum(0).tolist(); at = 0; G = 32
        for e0 in range(0, NEXP, G):
            if end[e0 + G - 1] == at: continue
            M = [(self.lut[E[k][e0:e0 + G].int()].flatten(-2).view(G, r, -1, 32) * torch.exp2(E[k + "_scale"][e0:e0 + G].float() - 127).bfloat16()[..., None]).flatten(-2) for k, r in (("w1", 4096), ("w2", 768))]
            for e in range(G):
                z = end[e0 + e]
                if z > at: r = row[at:z]; out.index_add_(0, r, ((act((lat[r] @ M[0][e].T).float()).bfloat16() * w[at:z]) @ M[1][e].T).float()); at = z
        return rms(out, f["norm"]).bfloat16() @ f["up"].T

    @torch.inference_mode()
    def run(self, X, edits=(), grab=(), logits=True, places=None, batch=12288, routed=8, progress=False):
        """X: lists of tokens. edits: [(block, which prompts, f)], f(h, prompt, place) -> h' on the states of ALL tokens of these prompts behind the block (n x H, float); every edit is a run of its own.
        places: for every prompt the places whose states are kept (grab: behind these blocks). -> logits of the last token: plain [prompts, vocab] and one [which, vocab] an edit; states [kept places, blocks, H]"""
        assert all(len(set(torch.as_tensor(w).tolist())) == len(w) for _, w, _ in edits), "a prompt twice in one edit"
        order = sorted(range(len(X)), key=lambda i: len(X[i])); groups = []                # prompts of like length together, about `batch` tokens each
        for i in order:
            if groups and (len(groups[-1]) + 1) * len(X[i]) <= batch: groups[-1].append(i)
            else: groups.append([i])
        class Run: pass
        R = []
        for ix in groups:
            r = Run(); r.ix = torch.tensor(ix); T = max(len(X[i]) for i in ix); r.len = torch.tensor([len(X[i]) for i in ix], device=0); x = torch.zeros(len(ix), T, dtype=torch.long)
            for j, i in enumerate(ix): x[j, :len(X[i])] = torch.tensor(X[i])
            e = self.emb[x].cuda().float(); r.s = [e, e.clone(), e.clone()]; r.edit = None; r.mask = torch.arange(T, device=0)[None] < r.len[:, None]; R.append(r)
        keep = None
        if grab: cum = [0]; [cum.append(cum[-1] + len(p)) for p in places]; keep = torch.zeros(cum[-1], len(grab), H)
        mix = lambda s, c: c[0] * s[0] + c[1] * s[1] + c[2] * s[2]

        def write(s, w, y):
            for i in range(3): s[i].mul_(w[0][i]).add_(y.float(), alpha=w[1][i])
        last = len(self.W)
        nxt = None; stream = torch.cuda.Stream()

        def fetch(b):
            with torch.cuda.stream(stream): w = self.W[b]; return {k: {n: t.cuda(non_blocking=True) for n, t in w[k].items()} for k in ("m", "f", "e") if k in w}, {k: w[k][1].cuda(non_blocking=True) for k in ("mix", "ffn", "sc") if k in w}
        nxt = fetch(0)
        for b, (w, (_, mqa, f, _)) in enumerate(zip(self.W, self.P)):
            torch.cuda.current_stream().wait_stream(stream); stream.synchronize(); M, N = nxt; nxt = fetch(b + 1) if b + 1 < last else None
            for r in R:
                x = rms(mix(r.s, w["mix"][0]), N["mix"]); short = rms(mix(r.s, w["sc"][0]), N["sc"]).bfloat16() if f == "E" else None; write(r.s, w["wmix"], self.mixer(x, M["m"], mqa)); r.short = short
            if f:
                for a in range(0, len(R), routed):          # the experts take the tokens of many prompts together: unpacking them is the work
                    Q = R[a:a + routed]; y = [act((rms(mix(r.s, w["ffn"][0]), N["ffn"]).bfloat16() @ M["f"]["w1"].T).float()).bfloat16() @ M["f"]["w2"].T for r in Q]
                    if f == "E":
                        z = self.routed(torch.cat([r.short[r.mask] for r in Q]), M["f"], M["e"]); c = 0
                        for r, t in zip(Q, y): n = int(r.mask.sum()); t[r.mask] += z[c:c + n]; c += n; r.short = None
                        del z
                    for r, t in zip(Q, y): write(r.s, w["wffn"], t)
                    del y, t
            torch.cuda.current_stream().synchronize(); del M, N                                  # the next copy may take this memory: first let all work on it end
            c = self.W[b + 1]["mix"][0] if b + 1 < last else self.out[0]
            if b in grab:
                for r in R:
                    if r.edit is not None: continue
                    h = mix(r.s, c)
                    for j, i in enumerate(r.ix.tolist()):
                        if len(places[i]): keep[cum[i]:cum[i + 1], grab.index(b)] = h[j, torch.tensor(places[i], device=0)].cpu()
            new = []
            for n, (l, which, fn) in enumerate(edits):
                if l != b: continue
                here = torch.zeros(len(X), dtype=torch.bool); here[torch.as_tensor(which)] = True
                for r in R:
                    if r.edit is not None: continue
                    k = here[r.ix].nonzero()[:, 0]
                    if not len(k): continue
                    q = Run(); g = k.cuda(); T = int(r.len[g].max()); q.ix, q.len, q.mask, q.edit = r.ix[k], r.len[g], r.mask[g][:, :T], n; q.s = [t[g][:, :T].clone() for t in r.s]; h = mix(q.s, c); row, col = q.mask.nonzero(as_tuple=True); d = torch.zeros_like(h); a = h[row, col]; d[row, col] = fn(a, q.ix.cuda()[row], col).float() - a
                    for i in range(3): q.s[i].add_(d, alpha=(w["wffn"] if f else w["wmix"])[1][i] / self.gain[b])
                    new.append(q)
            R += new
            if progress and b % 8 == 7: print(f"  block {b + 1}, {sum(int(r.len.sum()) for r in R)} tokens", flush=True)
        if not logits: return None, keep
        out = [torch.zeros(len(X), self.head.shape[0])] + [torch.zeros(len(w), self.head.shape[0]) for _, w, _ in edits]; pos = [torch.arange(len(X))] + [torch.full((len(X),), -1).scatter_(0, torch.as_tensor(w), torch.arange(len(w))) for _, w, _ in edits]; on = self.out[1].cuda(); head = self.head.float()      # in bf16 near answers tie, and a tie falls differently every time
        for r in R: h = mix(r.s, self.out[0])[torch.arange(len(r.ix), device=0), r.len - 1]; n = 0 if r.edit is None else r.edit + 1; out[n][pos[n][r.ix]] = (rms(h, on) @ head.T).cpu()
        return out, keep


CLOSED = "[THINK]Considering the limited time, I have to stop thinking here and give the answer directly, based on my reasoning so far.[/THINK]"      # what the server writes when the budget for thinking is used up


EMPTY = "[THINK][/THINK]"                                     # shorter, and the answers are as clear (`check`)


def chat(user, system=None, answer=EMPTY):
    """a question as the server puts it with the least thinking, and that closed: the next token is the first of the answer"""
    return '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS]' + (f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]" if system else "") + f"[INST]{user}[/INST]{answer}"


def engine_states(X, blocks, *flags):
    """the same states from the engine: X [windows, W] tokens -> {block: [windows, W, H]}"""
    import numpy as np, shutil, subprocess
    W = len(X[0]); d = f"/dev/shm/nano_check_{os.getpid()}"; os.makedirs(d)
    try:
        np.array(X, np.int32).tofile(d + "/ids.bin"); env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", QE_DEVICES="0", M5_LANE_STEP="1", M5_LANE_WORKERS="16", M5_LANE_SHARE="11", M5_SWAP_VALUE="1", M5_HOME_ANY="1")
        r = subprocess.run([ENGINE + "/build_mistral5/m5_run", "--model", MODEL, "--ctx", str(W + 64), "--kv", "ram", "--chunk", "8192", "--capture", d + "/ids.bin", d, str(W), "--cap-blocks", ",".join(map(str, blocks)), *flags], env=env, text=True, capture_output=True)
        if r.returncode: sys.exit((r.stdout + r.stderr)[-2000:])
        return {b: torch.from_numpy(np.fromfile(f"{d}/b{b}.f16", np.float16).reshape(len(X), W, H).astype(np.float32)) for b in blocks}
    finally: shutil.rmtree(d, ignore_errors=True)


def check(n=12, W=256, blocks=(0, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 38)):
    import glob
    T = tokenizer(); f = glob.glob(os.path.join(os.environ.get("HF_HOME", "/workspace/.hf_home"), "hub/datasets--*wikitext*/**/*.parquet"), recursive=True); import pyarrow.parquet as pq
    t = T.encode("".join(pq.read_table(sorted(x for x in f if "test" in x)[0])["text"].to_pylist()[:1500]), add_special_tokens=False).ids; X = [[1] + t[i * W:i * W + W - 1] for i in range(n)]; E = engine_states(X, list(blocks)); E8 = engine_states(X, list(blocks), "--no-fp8"); m = Nano(); import time; t0 = time.time()
    L, S = m.run(X, grab=list(blocks), places=[list(range(W))] * n); print(f"one pass over {n * W} tokens: {time.time() - t0:.1f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"); S = S.view(n, W, len(blocks), H); O = {}
    for j, b in enumerate(blocks): a, e = S[:, 1:, j], E[b][:, 1:]; O[b] = dict(cosine=float(torch.cosine_similarity(a, e, -1).median()), worst=float(torch.cosine_similarity(a, e, -1).quantile(.01)), error=float((a - e).norm() / e.norm()), rounding=float((E8[b][:, 1:] - e).norm() / e.norm()), against_unrounded=float((a - E8[b][:, 1:]).norm() / e.norm())); print(f"behind block {b:2d}: cosine {O[b]['cosine']:.4f}, the worst 1 % below {O[b]['worst']:.4f}, error {O[b]['error']:.3f} | the engine with and without rounding of its activations {O[b]['rounding']:.3f}, this against the engine without {O[b]['against_unrounded']:.3f}")
    Q = ["The capital of France is", "Two plus two equals", "The opposite of hot is"]; q = [[1] + T.encode(x, add_special_tokens=False).ids for x in Q]; L, _ = m.run(q); print([(x, [T.decode([i]) for i in l.topk(3)[1].tolist()]) for x, l in zip(Q, L[0])])
    U = ["Anna from Paris got married in March. " + q for q in ("Which month is mentioned? Answer with one word.", "What is the person's name? Answer with one word.", "Which city is mentioned? Answer with one word.")] + [f"Peter from Rome felt {w}. On a scale from 0 to 9, how happy is this person? Answer with one digit." for w in ("gloomy", "content", "ecstatic")]
    for n, a in (("thinking closed as the server does", CLOSED), ("empty thinking", "[THINK][/THINK]")): L, _ = m.run([T.encode(chat(u, answer=a), add_special_tokens=False).ids for u in U]); print(n + ":", [[(T.decode([i], skip_special_tokens=False), round(p, 2)) for p, i in zip(*(z.tolist() for z in l.softmax(-1).topk(2)))] for l in L[0]])
    b = 20; i = blocks.index(b); d = torch.randn(H) * 5; L, _ = m.run(X[:2], edits=[(b, [0, 1], lambda h, p, t: h), (b, [0, 1], lambda h, p, t: h + d.cuda())]); print("an edit that changes nothing moves the logits by", float((L[1] - L[0]).abs().max()), "; a real one by", float((L[2] - L[0]).abs().max()))
    json.dump(O, open(f"{HERE}/results/nano_check.json", "w"), indent=1)


if __name__ == "__main__": check()
