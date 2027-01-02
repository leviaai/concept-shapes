"""The edit as a tool: a story, a name, and how that person should feel. Finds the place by rule (the last two sentences that name the person), reads how happy the model is about to write them, and adds one vector in five value heads to the finished memory of the prompt, once.
    python -m phase3.night.steer export MODEL OUT ENTRY                          the vectors, their scale and the observer -> results/.../channel.json (a few kB)
    python -m phase3.night.steer write MODEL STORY.txt NAME [+2|-2|=7] [TASK]    unedited and edited text, and what was read before writing"""
import json, re, sys
import numpy as np, torch
from shapes.record import HERE
from phase2.emotion import short
from .aim import heads
from .engine import Model, Prompts
from .stories import AGAIN


PRON = {"he", "she", "they", "his", "her", "him", "their", "them"}
PLAIN = {*PRON, *"a an the in on at by for from of to with when then after before later that this there it its once all everybody nobody somebody everyone two three in".split()}


def split(story, name, last=2):
    """sentences; those to be edited are tagged 'outcome': the last two that speak of the person. A sentence speaks of the person if it names them, or if it follows such a sentence, holds he, she, they, ... and no other name"""
    S = [s for s in re.findall(r"\s*.*?[.!?][\"')\u201d]*(?=\s|$)|.+$", story.strip(), re.S) if s]; on, prev = [], False
    for s in S:
        w = re.findall(r"[A-Za-z\u00c0-\u024f'-]+", s); other = any(x[0].isupper() and x != "I" and x != name for x in w[1:]) or (w and w[0][0].isupper() and w[0].lower() not in PLAIN and w[0] != name); here = name in w; prev = here or (prev and not other and any(x.lower() in PRON for x in w)); on.append(prev)
    ix = [i for i, v in enumerate(on) if v][-last:]; assert ix, f"{name} is not named in the story"; return [("outcome" if i in ix else "story", s) for i, s in enumerate(S)]


def export(model, out, entry):
    F = f"{HERE}/data/phase3/{short(model)}/night/"; D = torch.load(F + out + "_directions.pt")[entry]["D"].float(); o = torch.load(F + out + "_observer.pt", weights_only=False); assert o["entry"] == entry; V = {f"{p // 2}.{h}": D[p].mean(0)[h * 128:(h + 1) * 128] for p, h in heads(D)}
    json.dump(dict(model=model, entry=entry, what="value head layer.head -> vector added to the value (before rotation is of no matter for values) of every token of the place, times strength", vectors={k: [round(x, 5) for x in v.tolist()] for k, v in V.items()}, observer=dict(mean=o["m"].tolist(), sd=o["s"].tolist(), weights=o["w"].tolist())), open(f"{HERE}/results/phase3/{short(model)}/night/channel.json", "w")); print("written", list(V))


class Steer:
    def __init__(self, model, b=None):
        self.b = b or Model(model); J = json.load(open(f"{HERE}/results/phase3/{short(model)}/night/channel.json")); self.D = torch.zeros(len(self.b.parts), 1, self.b.d, device=0); self.V = []
        for k, v in J["vectors"].items(): l, h = map(int, k.split(".")); v = torch.tensor(v, device=0); self.D[2 * l + 1, 0, h * 128:(h + 1) * 128] = v; self.V.append((2 * l + 1, h, v / v.norm()))
        self.o = {k: torch.tensor(v, device=0).float() for k, v in J["observer"].items()}

    def read(self, P):
        """how happy the person is about to be written, 0 to 9, from the clean memory of the place"""
        K = P.record(); W = P.at(("outcome",)).float()[:, :-1]; W = W / W.sum(1, keepdim=True); z = torch.stack([(K[self.b.parts[p]][:, :, h * 128:(h + 1) * 128].float() @ v * W).sum(1) for p, h, v in self.V], 1); return self.o["weights"][0] + ((z - self.o["mean"]) / self.o["sd"]) @ self.o["weights"][1:]

    def __call__(self, story, name, want=None, task=AGAIN, gain=1.9, cap=2., k=1, n=120, seed=0):
        """want: '+2', '-2' (points from where it stands) or '=7' (a level). gain: strength a point"""
        P = Prompts(self.b, [split(story, name) + [("task", "\n\n" + task.replace("{A}", name))]]); f = float(self.read(P)[0]); x = 0. if want is None else gain * (float(want[1:]) - f if want[0] == "=" else float(want)); x = float(np.clip(x, -cap, cap)); e = dict(D=self.D, W=P.at(("outcome",)).float()[..., None] * x, mode="late") if x else None; Y = P.write(e, k, n, seed=seed); return dict(read=round(f, 2), strength=round(x, 3), texts=[self.b.tok.decode(y, skip_special_tokens=True).strip() for y in Y.reshape(-1, Y.shape[-1])])


if __name__ == "__main__":
    if sys.argv[1] == "export": export(*sys.argv[2:])
    else:
        _, _, model, path, name, want, *task = sys.argv; s = Steer(model); t = open(path).read()
        for w in (None, want): print(f"[{w or 'unedited'}]", s(t, name, w, *(task[:1] or [AGAIN])), "\n")
