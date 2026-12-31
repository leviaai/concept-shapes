"""The hard case for a detector: the same words where they do NOT mean the concept ("the cold war", "in good faith", "a hot topic").
    python -m shapes.senses MODEL    -> results/senses_<model>.json
open: how often the detector of quality.py lets the edit through at that word, against new sentences of the templates (open_real) and against free sentences that mean it (open_same_meaning). kl: how far the next words move when the edit does get through.
A detector taught with half of the other senses as counterexamples was tried and dropped: it closed on most free sentences with the real meaning too."""
import json, sys
import torch
from .fields import fit
from .quality import General, detector, forward, wiki
from .record import HERE
from .steer import Bench, Lab

OTHER = {
    "temperature": [("The historian wrote a long book about the", " cold", " war between the two powers"), ("Tom stayed in bed because he had caught a", " cold", " and was coughing"), ("She gave him the", " cold", " shoulder all evening"), ("The report calls it a", " hot", " topic among lawyers"), ("He ate a", " hot", " dog at the stadium"), ("The company is", " hot", " on the heels of its rival"), ("They received a", " warm", " welcome from the mayor"), ("The players did a short", " warm", " up before the match"), ("All the teenagers think the band is", " cool", " and buy its records"), ("Keep a", " cool", " head when you negotiate"), ("He has a", " mild", " form of the disease"), ("The court gave him a", " mild", " sentence for the theft"), ("The government is", " freezing", " the accounts of the bank"), ("The film sends a", " chilly", " message about power")],
    "quality": [("Both sides negotiated in", " good", " faith for a week"), ("The train carried", " good", " numbers of passengers"), ("He left the country for", " good", " in 1950"), ("The museum shows the history of", " great", " Britain and its colonies"), ("Her", " great", " grandfather was a sailor"), ("A", " great", " deal of water was lost"), ("The verb is in the present", " perfect", " tense here"), ("Six is a", " perfect", " number because its divisors add up to it"), ("They could not collect the", " bad", " debt from the firm"), ("The disk has a", " bad", " sector near the end"), ("Is it", " okay", " if I open the window"), ("The pilot gave the", " okay", " to start the engines"), ("It took an", " awful", " lot of time to finish"), ("The ambassador thanked His", " excellent", " Majesty in the letter")],
}

# the meaning itself, but written like the sentences above and unlike the templates: a detector that only knows its templates fails here
SAME = {
    "temperature": [("The soup had gone", " cold", " before anyone sat down"), ("Swimmers complained that the lake was too", " cold", " in May"), ("The pan was so", " hot", " that the butter burned"), ("Drink plenty of water on", " hot", " afternoons in the city"), ("She put on a", " warm", " coat before leaving the cabin"), ("The bricks stay", " warm", " for hours after sunset"), ("Store the bottles in a", " cool", " cellar away from sunlight"), ("A", " mild", " winter means fewer people need heating"), ("The hikers were", " freezing", " in their wet clothes"), ("A", " chilly", " breeze came through the broken window")],
    "quality": [("He is a", " good", " carpenter and people trust his work"), ("It was a", " good", " idea to repair the roof early"), ("We had a", " great", " holiday by the sea this year"), ("The orchestra gave a", " great", " performance last night"), ("The surgeon did a", " perfect", " job on the knee"), ("The bread was", " bad", " so they sent it back"), ("It was a", " bad", " decision to sell the house"), ("The smell in the cellar was", " awful", " after the flood"), ("Critics wrote an", " excellent", " review of the play"), ("His French is", " okay", " but he makes mistakes")],
}

if __name__ == "__main__":
    lab = Lab(sys.argv[1]); layers = sorted({round(len(lab.L) * d) for d in (.1, .25, .4, .6)}); O = {}; enc = lambda t: lab.tok.encode(t, add_special_tokens=False); text = wiki(lab.tok, 64, 40)
    ordinary = {l: torch.cat([g[l].cpu() for _, _, g in forward(lab, text, grab=[l])]) for l in layers}
    for name, R in OTHER.items():
        B = Bench(lab, name, n_val=1, n_test=1); H = B.H.float().cuda(); held = lab.run(lab.prompts(name, "test", 8), states=True).reshape(8, B.V, 3, *H.shape[2:])[:, :, 0].float().cuda(); O[name] = {}
        pre, post = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", ".<|im_end|>\n"; R = R + SAME[name]; n_other = len(OTHER[name]); X = [enc(pre + a) + enc(w) + enc(z + post) for a, w, z in R]; at = [len(enc(pre + a)) + len(enc(w)) - 1 for a, w, _ in R]; order = sorted(range(len(X)), key=lambda i: len(X[i]))
        G = {l: [None] * len(X) for l in layers}; rest = {l: [] for l in layers}
        for ix, _, g in forward(lab, X, grab=layers, batch=1):
            i = ix[0]
            if i >= n_other:
                for l in layers: G[l][i] = g[l][at[i] - 1]
                continue
            for l in layers: G[l][i] = g[l][at[i] - 1]; rest[l].append(torch.cat([g[l][:at[i] - 1], g[l][at[i]:]]).cpu())
        for l in layers:
            other = torch.stack(G[l][:n_other]); same = torch.stack(G[l][n_other:]); plain, _ = detector(H[:, :, l], ordinary[l], torch.cat(rest[l])); real = plain(held[:, :, l].flatten(0, 1)).double().mean().item(); o = plain(other)
            f = fit(H[:, B.src, l].flatten(0, 1), H[:, [B.nxt(v) for v in B.src], l].flatten(0, 1), "affine", 11); kl = []
            for i in range(n_other):
                a = next(forward(lab, [X[i]], last=False))[1]; e = lambda h, k=at[i] - 1: torch.cat([h[:k], f(h[k:k + 1]).to(h), h[k + 1:]]); b = next(forward(lab, [X[i]], l, e, last=False))[1]; p, q = a.log_softmax(-1), b.log_softmax(-1); kl.append((p.exp() * (p - q)).sum(-1)[0, at[i]:].mean().item())
            O[name][l] = dict(open_real=round(real, 3), open_same_meaning=round(plain(same).double().mean().item(), 3), open_other=round(o.double().mean().item(), 3), kl_through=round(sum(kl) / len(kl), 4)); print(name, l, O[name][l], flush=True)
    json.dump(O, open(f"{HERE}/results/senses_{sys.argv[1].split('/')[-1]}.json", "w"), indent=1)
