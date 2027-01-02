"""Where else does the channel hold something? Projection of the clean memory of five value heads on the edit's vector at every token of the prompt: a reading of the whole story, token by token, for whoever is spoken of there.
    python -m phase3.night.trace MODEL OUT [stories]      -> results/.../OUT_trace.json (numbers only); prints the strongest tokens"""
import json, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .aim import heads


def scores(P, D, K=None):
    """[rows, columns]: mean over heads of the projection, each head in units of its own spread over the tokens"""
    K = K or P.record(); O = 0; m = P.mask[:, :-1].bool()
    for p, h in heads(D): v = D[p].float().mean(0)[h * 128:(h + 1) * 128].cuda(); z = K[P.b.parts[p]][:, :, h * 128:(h + 1) * 128].float() @ (v / v.norm()); O = O + (z - z[m].mean()) / z[m].std()
    return O / len(heads(D))


def main(model, out, n=96):
    from . import configs
    from .engine import Model, Prompts
    from .stories import BANK, rows
    b = Model(model); D = torch.load(f"{HERE}/data/phase3/{short(model)}/night/{out}_directions.pt")["channel, mean"]["D"]; R = configs.n3p(b)["rows"][:int(n)]; A, B, good = [], [], []
    G = np.load(f"{HERE}/results/phase3/{short(model)}/night/n3p_read.npz")["none|"]
    for at in range(0, len(R), 32):
        r = R[at:at + 32]; P = Prompts(b, [x["pieces"]["none"] for x in r]); z = scores(P, D); a, c = P.at(("outcome", "after"))[:, :-1], P.at(("B",))[:, :-1]; A += ((z * a).sum(1) / a.sum(1)).tolist(); B += ((z * c).sum(1) / c.sum(1)).tolist()
        if at == 0:
            for i in range(3): t = [(round(float(z[i, j]), 1), b.tok.decode([int(P.x[i, j])])) for j in range(P.w - 1) if P.mask[i, j]]; print("".join(f"{s}[{v:+.1f}]" if abs(v) > 1.2 else s for v, s in t[20:]), "\n")
    fa, fb = (np.nanmean(G[:len(R), :, q], 1) for q in (0, 1)); ok = ~np.isnan(fa + fb); c = lambda x, y: round(float(np.corrcoef(np.array(x)[ok], y[ok])[0, 1]), 2); O = dict(at_A_against_A=c(A, fa), at_A_against_B=c(A, fb), at_B_against_B=c(B, fb), at_B_against_A=c(B, fa)); print(O); json.dump(O, open(f"{HERE}/results/phase3/{short(model)}/night/{out}_trace.json", "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
