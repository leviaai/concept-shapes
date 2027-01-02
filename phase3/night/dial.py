"""N25: one dial, two places. The five feeling vectors of the channel (found behind the outcome), put on the words BEFORE the outcome -> entries "feeling vector, ..." in wish_directions.pt
    python -m phase3.night.dial MODEL"""
import sys
import torch
from shapes.record import HERE
from phase2.emotion import short
from .preference import KINDS

if __name__ == "__main__":
    F = f"{HERE}/data/phase3/{short(sys.argv[1])}/night/"; T = torch.load(F + "wish_directions.pt"); v = torch.load(F + "n3_directions.pt")["channel, mean"]["D"].float().mean(1, keepdim=True); w = T["wish, block, before"]["D"].float(); five = (v.abs() > 0).float()
    for name, cut in (("motive stop", slice(0, 1)), ("before", slice(0, 2))):
        D = torch.zeros(v.shape[0], len(KINDS), v.shape[2]); D[:, cut] = v; T[f"feeling vector, {name}"] = dict(D=D); D = torch.zeros_like(D); D[:, cut] = w[:, cut] * five; T[f"wish in the channel, {name}"] = dict(D=D)
    torch.save(T, F + "wish_directions.pt"); print("saved", [n for n in T if "channel" in n or "feeling" in n])
