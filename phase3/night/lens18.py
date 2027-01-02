"""What does a value head write? D of one key-value head -> through the output matrix of every query head that reads it -> unembedding. Weights only, on the processor.
    python -m phase3.night.lens18 MODEL OUT ENTRY LAYER HEAD"""
import glob, json, os, sys
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from shapes.record import HERE
from phase2.emotion import short


def weight(model, names):
    d = glob.glob(f"{os.environ['HF_HOME']}/hub/models--{model.replace('/', '--')}/snapshots/*/")[0]; ix = json.load(open(d + "model.safetensors.index.json"))["weight_map"]; O = {}
    for n in names:
        with safe_open(d + ix[n], "pt") as f: O[n] = f.get_tensor(n).float()
    return O


def main(model, out, entry, l, h):
    l, h = int(l), int(h); D = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt")[entry]["D"].float(); W = weight(model, [f"model.layers.{l}.self_attn.o_proj.weight", "lm_head.weight", "model.norm.weight"]); o, U, nm = W.values(); tok = AutoTokenizer.from_pretrained(model); d = o.shape[1] // 28; v = D[2 * l + 1].view(D.shape[1], -1, d)[:, h]; q = 28 // (D.shape[2] // d); print("cosine of the five kinds of tokens", torch.nn.functional.normalize(v, dim=1) @ torch.nn.functional.normalize(v, dim=1).T); x = v.mean(0); U = U - U.mean(0); tot = 0
    for j in range(h * q, h * q + q): r = o[:, j * d:(j + 1) * d] @ x; tot = tot + r; s = U @ (r * nm); a = [tok.decode([t]) for t in s.topk(10).indices]; z = [tok.decode([t]) for t in (-s).topk(10).indices]; print(f"query head {l}.{j} writes {float(r.norm()):.2f} | + {a} | - {z}")
    s = U @ (tot * nm); print("ALL TOGETHER | +", [tok.decode([t]) for t in s.topk(24).indices], "\n| -", [tok.decode([t]) for t in (-s).topk(24).indices])


if __name__ == "__main__": main(*sys.argv[1:])
