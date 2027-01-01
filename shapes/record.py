"""The state behind every layer at two places: the last token of the value ("word"), and the end of TAIL, the same words behind every value ("after"): there the state no longer has to say which word it was.
    python -m shapes.record Qwen/Qwen2.5-7B-Instruct       any Hugging Face causal model whose inner model has .layers (Qwen, Pythia, OLMo, ...)
    python -m shapes.record MODEL --packed [--seed N]      as Nano is read
    python -m shapes.record nano [--seed N]                Mistral 5 Nano, read by the engine of QENano-Turbo-3090 (NANO_ENGINE, default: the folder beside this one). The card has to be free
    python -m shapes.record mean NAME NAME-s1 ...          the mean state of several recordings that differ only in the order of the sentences -> data/<NAME>-mean.npz
--seed: another order of the sentences in the shared windows, so other neighbours (file <model>-s<N>). One order is one draw of the noise from neighbours: average several
-> data/<model>.npz: layers, and per concept [templates, values, 2 places, layers, width] in half precision"""
import json, os, shutil, subprocess, sys
import numpy as np
from .concepts import ALL

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__))); DATA = os.path.join(HERE, "data"); TAIL = ", and because of that"


def workers(most=32):
    """how many processes: what this container may use, not what the host has"""
    n = len(os.sched_getaffinity(0))
    try: q, p = open("/sys/fs/cgroup/cpu.max").read().split(); n = n if q == "max" else min(n, int(q) // int(p))
    except (OSError, ValueError): pass
    return max(1, min(most, n - 2))


def rows():
    return [(i, c * len(k.openings) + o, v, t) for i, k in enumerate(ALL) for c, o, v, t in k.sentences()]


def pack(R, S, layers, name):
    """S [rows, 2, layers, width] -> per concept"""
    os.makedirs(DATA, exist_ok=True); out = {}; at = 0
    for i, k in enumerate(ALL):
        n = sum(r[0] == i for r in R); out[k.name] = S[at:at + n].reshape(n // len(k.values), len(k.values), 2, len(layers), -1).astype(np.float16); at += n
        assert np.isfinite(out[k.name]).all(), k.name
    np.savez(os.path.join(DATA, name + ".npz"), layers=np.array(layers), **out); print(name, S.shape)


def tokens(R, enc):
    """tokens of every sentence with the tail, and the two places in it"""
    tail = enc(TAIL); T = [enc(r[3]) + tail for r in R]; return T, [(len(t) - len(tail) - 1, len(t) - 1) for t in T]


WINDOW = 8192


def packed(Q, P, bos, pad, seed=0):
    """sentences one behind the other in windows, mixed, so that a neighbour is noise and never a hint: one sentence a window takes Nano's engine hours. The same order for every model; seed: another one"""
    X, at = [], np.zeros((len(Q), 2), int)
    for i in np.random.default_rng(seed).permutation(len(Q)):
        t = [bos] + Q[i]
        if len(X) % WINDOW + len(t) > WINDOW: X += [pad] * (WINDOW - len(X) % WINDOW)
        at[i] = [len(X) + 1 + p for p in P[i]]; X += t
    return X + [pad] * (-len(X) % WINDOW), at


def hf_packed(model, seed=0):
    """another model, read exactly as Nano is: the fair comparison with it"""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); m = AutoModel.from_pretrained(model, dtype=torch.float16 if "14B" in model else torch.bfloat16, device_map="auto", max_memory={0: "15GiB", "cpu": "120GiB"}).eval()
    R = rows(); T, P = tokens(R, lambda t: tok.encode(t, add_special_tokens=False)); X, at = packed(T, P, tok.pad_token_id, tok.pad_token_id, seed); n = len(m.layers); S = np.zeros((len(R), 2, n, m.config.hidden_size), np.float32); got = {}; hooks = [l.register_forward_hook(lambda _, __, out, i=i: got.__setitem__(i, out[0] if isinstance(out, tuple) else out)) for i, l in enumerate(m.layers)]
    with torch.inference_mode():
        for w in range(len(X) // WINDOW):
            m(torch.tensor(X[w * WINDOW:(w + 1) * WINDOW])[None].to(0), use_cache=False); r, c = np.nonzero(at // WINDOW == w); z = torch.tensor(at[r, c] % WINDOW)
            for i in range(n): S[r, c, i] = got[i][0, z.to(got[i].device)].float().cpu().numpy()
    pack(R, S, [round((i + 1) / n, 4) for i in range(n)], model.split("/")[-1] + "-packed" + (f"-s{seed}" if seed else ""))


def hf(model):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16 if "14B" in model else torch.bfloat16, device_map="auto", max_memory={0: "20GiB", "cpu": "120GiB"}).eval()
    tok.pad_token_id = tok.pad_token_id or 0; R = rows(); L = m.base_model.layers; T, P = tokens(R, lambda t: tok.encode(t, add_special_tokens=False)); order = sorted(range(len(R)), key=lambda i: len(T[i])); S = None; got = {}
    hooks = [l.register_forward_hook(lambda _, __, out, i=i: got.__setitem__(i, out[0] if isinstance(out, tuple) else out)) for i, l in enumerate(L)]
    with torch.inference_mode():
        for at in range(0, len(R), 128):
            ix = order[at:at + 128]; w = max(len(T[i]) for i in ix); x = torch.full((len(ix), w), tok.pad_token_id); mask = torch.zeros_like(x)
            for j, i in enumerate(ix): x[j, :len(T[i])] = torch.tensor(T[i]); mask[j, :len(T[i])] = 1
            m.base_model(x.to(0), attention_mask=mask.to(0), use_cache=False); e = torch.tensor([P[i] for i in ix]); j = torch.arange(len(ix))[:, None]
            H = torch.stack([got[i][j.to(got[i].device), e.to(got[i].device)].float().cpu() for i in range(len(L))], 2)
            if S is None: S = np.zeros((len(R), *H.shape[1:]), np.float32)
            S[ix] = H.numpy()
    [h.remove() for h in hooks]; pack(R, S, [round((i + 1) / len(L), 4) for i in range(len(L))], model.split("/")[-1])


def nano(seed=0, blocks=(4, 8, 12, 16, 20, 22, 24, 26, 28, 30, 32, 35)):
    E = os.environ.get("NANO_ENGINE") or os.path.join(os.path.dirname(HERE), "QENano-Turbo-3090"); M = os.environ.get("MODEL") or E + "/models/Mistral-5-Nano"
    sys.path.insert(0, E + "/server")
    from formats import tekken
    from tokenizers import Tokenizer
    T = Tokenizer.from_str(tekken.tokenizer_json(M + "/tekken.json")[0]); R = rows(); Q, P = tokens(R, lambda t: T.encode(t, add_special_tokens=False).ids); X, at = packed(Q, P, 1, 2, seed); W = WINDOW
    d = "/dev/shm/concept_shapes"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    try:
        np.array(X, np.int32).tofile(d + "/ids.bin"); print(len(X), "tokens")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", QE_DEVICES="0", M5_LANE_STEP="1", M5_LANE_WORKERS="16", M5_LANE_SHARE="11", M5_SWAP_VALUE="1", M5_HOME_ANY="1")
        r = subprocess.run([E + "/build_mistral5/m5_run", "--model", M, "--ctx", str(W + 64), "--kv", "ram", "--chunk", "8192", "--capture", d + "/ids.bin", d, str(W), "--cap-blocks", ",".join(map(str, blocks))], env=env, text=True, capture_output=True)
        if r.returncode: sys.exit((r.stdout + r.stderr)[-2000:])
        S = np.stack([np.memmap(f"{d}/b{b}.f16", np.float16, "r").reshape(-1, 3072)[at] for b in blocks], 2).astype(np.float32)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    pack(R, S, [round((b + 1) / 40, 4) for b in blocks], "Mistral-5-Nano" + (f"-s{seed}" if seed else ""))


def mean(names):
    """the same sentences, read several times among other neighbours -> their mean state, one concept after the other"""
    F = [np.load(f"{DATA}/{n}.npz") for n in names]; assert all(list(f.files) == list(F[0].files) and (f["layers"] == F[0]["layers"]).all() for f in F); np.savez(f"{DATA}/{names[0]}-mean.npz", layers=F[0]["layers"], **{k: (sum(f[k].astype(np.float32) for f in F) / len(F)).astype(np.float16) for k in F[0].files if k != "layers"}); print(names[0] + "-mean", len(F), "recordings")


if __name__ == "__main__":
    a = sys.argv[1:]; seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 0
    mean(a[1:]) if a[0] == "mean" else nano(seed) if a[0] == "nano" else hf_packed(a[0], seed) if "--packed" in a else hf(a[0])
