"""Ridge strengths chosen by cross-validation in geom.py, handed to directions.py.    python -m phase3.night.auto MODEL OUT"""
import json, sys
from shapes.record import HERE
from phase2.emotion import short
from . import directions


def main(model, out):
    F = json.load(open(f"{HERE}/results/phase3/{short(model)}/night/{out}_geometry.json"))["foretold"]; best = lambda n: max((l for l in F[n] if float(l) < 1e3), key=lambda l: F[n][l]); L = [best("stretch, five kinds"), best("in the span of natural differences"), best("raw units, five kinds"), best("values")]; print("ridge: natural units, span, raw units, values only", L, flush=True); directions.main(model, out, *L)


if __name__ == "__main__": main(*sys.argv[1:])
