"""Two arms on the same stories, clash cells: differences story by story, families drawn again.
    python -m phase4.versus MODEL NAME[,NAME] "ARM" "AGAINST;AGAINST" [read | second]"""
import sys
import numpy as np
from phase3.night.verdict import boot
from .table import measures, read


def main(model, names, a, others, tag="read"):
    R, G, N, X = read(model, names.split(","), tag); e = np.array([r["k"] for r in R]); m = measures(R, G, N, a)
    for o in others.split(";"):
        q = measures(R, G, N, o); d = {k: boot(lambda i: np.nanmean((m[k] - q[k])[i]), e, 2000)[:3] for k in ("move clash", "right clash", "wrong clash")}; rate = lambda u: (lambda i: -np.nanmean(u["right clash"][i]) / np.nanmean(u["move clash"][i])); s = boot(lambda i: np.nanmean(m["move clash"][i]) / np.nanmean(q["move clash"][i]), e, 2000)[:3]; print(f"{a} minus {o}: movement {d['move clash']} (share {s}), facts {d['right clash']}, wrong {d['wrong clash']}; points a point: {boot(rate(m), e, 2000)[:3]} against {boot(rate(q), e, 2000)[:3]}", flush=True)


if __name__ == "__main__": main(*sys.argv[1:])
