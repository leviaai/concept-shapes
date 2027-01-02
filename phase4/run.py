"""The runner and the judge of phase3.night with the configurations of phase 4; texts -> data/phase4/<model>/NAME.json (not in git), numbers -> results/phase4/<model>/NAME_*.npz
    python -m phase4.run MODEL NAME CONFIG [ARGUMENTS]
    python -m phase4.run judge MODEL NAME [full | ""] [JUDGE TAG]"""
import os, sys
from shapes.record import HERE
from phase2.emotion import short


def where(model, name):
    for d in ("data", "results"): os.makedirs(f"{HERE}/{d}/phase4/{short(model)}", exist_ok=True)
    return f"../../../phase4/{short(model)}/{name}"


def main(model, name, config, *more):
    from phase3.night import configs, run
    from . import configs as mine
    setattr(configs, config, getattr(mine, config)); run.main(model, where(model, name), config, *more)


if __name__ == "__main__":
    if sys.argv[1] == "judge": from phase3.night.judge import read; read(sys.argv[2], where(*sys.argv[2:4]), *sys.argv[4:])
    elif sys.argv[1] == "concepts":                                        # python -m phase4.run concepts MODEL NAME q1,q2: the questions of phase3.night.concepts
        from phase3.night.concepts import main as more; more(sys.argv[2], where(*sys.argv[2:4]), sys.argv[4])
    else: main(*sys.argv[1:])
