"""Plain cuts of the mean difference, to go beside the fitted edits.    python -m phase3.night.simple MODEL OUT      adds to OUT_directions.pt: "mean difference, values", "mean difference, keys", "mean difference, values, one kind" """
import sys
import torch
from shapes.record import HERE
from phase2.emotion import short


def main(model, out):
    F = f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt"; E = torch.load(F); D = E["mean difference"]["D"]; v = (torch.arange(len(D)) % 2).to(D.dtype).view(-1, 1, 1); E["mean difference, values"] = dict(D=D * v); E["mean difference, keys"] = dict(D=D * (1 - v)); E["mean difference, values, one kind"] = dict(D=(D * v).mean(1, keepdim=True).expand_as(D).contiguous()); torch.save(E, F); print(list(E))


if __name__ == "__main__": main(*sys.argv[1:])
