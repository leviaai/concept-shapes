"""Walk along shapes in Mistral 5 Nano with what its engine can do today: add ONE constant vector to every token of the answer.
A shape has more than one direction. Mixed in the right proportion they are again one vector, so a ring gives a dial with an angle.
    python -m shapes.nano vectors                         -> data/nano_vectors/  (gguf, for QE_STEER_DIR)
    (start the engine with them, see README)
    python -m shapes.nano walk [--dev]                    -> results/nano_walk.json

  mood    the emotion ring: 8 angles, from the 17 words of the emotion wheel. 0 = pleased, 90 = aroused, 180 = displeased, 270 = drowsy
  season  the month ring: 6 angles, every second month
  arc     happiness: its line, its bend, and the bend turned round, one by one
  sae     single features of the SAE at the same block, chosen by what they push (excitement, summer, winter, mourning)
  random  directions of the same length: what any push does
The prompts say nothing about mood or season. Each story is judged without knowing what was pushed, by the same model without steering: pleasant 0 to 9, energy 0 to 9, month, sound English, does what was asked."""
import argparse, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .concepts import BY_NAME
from .record import DATA, HERE

BLOCKS = (26, 30); OUT = f"{DATA}/nano_vectors"; URL = os.environ.get("NANO_URL", "http://127.0.0.1:18081/v1/")
MOOD = list(range(0, 360, 45)); SEASON = list(range(0, 12, 2)); MONTHS = BY_NAME["month"].values
STORY = ["Write a short scene: somebody walks to the station.", "Write a short scene: two people share a table in a cafe.", "Write a short scene: a woman opens a letter.", "Write a short scene: a man repairs a bicycle in front of his house.", "Write a short scene: a child looks out of the window.", "Write a short scene: the last bus arrives in a village.",
         "Write a short scene: somebody waits in a garden.", "Write a short scene: two sisters talk on the phone.", "Write a short scene: a teacher comes home from work.", "Write a short scene: a dog runs along a river.", "Write a short scene: a baker opens the shop.", "Write a short scene: friends meet on a bridge.",
         "Write a short scene: a student moves into a new room.", "Write a short scene: an old man feeds the birds.", "Write a short scene: a family sits down to eat.", "Write a short scene: a driver stops at the side of the road."]


def write(path, v, block, text):
    import gguf
    w = gguf.GGUFWriter(path + ".gguf", "controlvector"); w.add_uint32("controlvector.layer_count", 40)
    for l in range(40): w.add_tensor(f"direction.{l}", (v if l == block else np.zeros(3072)).astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); n = os.path.basename(path)
    json.dump(dict(name=n, mode="add", scale=1.0, layer_range=[block, block], hidden_size=3072, direction=text, effects=dict(intended="more of the concept"), compatibility=dict(model=["Mistral-5-Nano"])), open(path + ".json", "w"), indent=1)


def vectors():
    from .sae import SAE
    Z = np.load(f"{DATA}/Mistral-5-Nano.npz"); L = [round(d * 40) - 1 for d in Z["layers"].tolist()]; os.makedirs(OUT, exist_ok=True); rng = np.random.default_rng(0)
    for b in BLOCKS:
        s = SAE(b); i = L.index(b); X = lambda n: Z[n][:, :, 0, i].astype(np.float64); size = np.median(np.linalg.norm(np.concatenate([X(n).reshape(-1, 3072) for n in ("happiness", "month", "emotion wheel")]), axis=1)); gain = s.cfg["gain"]; V = {}

        def fit(n, F):                                      # centroids ~ mean + F @ directions, a little ridge
            m = X(n).mean(0); m = m - m.mean(0); F = F - F.mean(0); return np.linalg.solve(F.T @ F + 1e-2 * np.trace(F.T @ F) / F.shape[1] * np.eye(F.shape[1]), F.T @ m)
        c = BY_NAME["emotion wheel"]; w = np.radians(np.array(c.coord, float)); D = fit("emotion wheel", np.stack([np.cos(w), np.sin(w)], 1)); print(f"block {b}: size of a state {size:.0f}, gain {gain:.2f}; emotion ring: length of cos {np.linalg.norm(D[0]):.1f}, sin {np.linalg.norm(D[1]):.1f}, cosine between them {D[0] @ D[1] / np.linalg.norm(D[0]) / np.linalg.norm(D[1]):+.2f}")
        for a in MOOD: t = np.radians(a); V[f"mood{a}"] = np.cos(t) * D[0] + np.sin(t) * D[1]
        w = 2 * np.pi * np.arange(12) / 12; D = fit("month", np.stack([np.cos(w), np.sin(w)], 1))
        for m in SEASON: t = 2 * np.pi * m / 12; V[f"month{m}"] = np.cos(t) * D[0] + np.sin(t) * D[1]
        n = len(BY_NAME["happiness"].values); x = np.linspace(-1, 1, n); D = fit("happiness", np.stack([x, x ** 2 - (x ** 2).mean()], 1)); V["happy_line"] = D[0]; V["happy_bend"] = D[1]; V["happy_bendback"] = -D[1]
        if b == 26:
            for k, f in dict(sae_excite=19242, sae_mourn=892, sae_summer=13972, sae_winter=25771, sae_plus=30573).items(): V[k] = s.W_dec[f].numpy().astype(np.float64)
        for r in range(2): V[f"random{r}"] = rng.normal(size=3072)
        for k, v in V.items(): write(f"{OUT}/{k}_b{b}", v / np.linalg.norm(v) * size / 10 / gain, b, k)              # scale 1 = a tenth of the size of a state
    print(len(os.listdir(OUT)) // 2, "vectors in", OUT)


def post(b, path="chat/completions"):
    r = urllib.request.Request(URL + path, json.dumps(b).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=900))["choices"][0]["message"].get("content") or ""


def tell(model, q, vec, scale):
    return post(dict(model=model, messages=[dict(role="user", content=q + " About 60 words, plain sentences.")], max_tokens=400, temperature=0, reasoning_effort="low", thinking_budget=1, steering=dict(vector=vec, scale=scale, start="answer") if vec else False))


def judge(model, q, t):
    p = f"Task: {q}\n\nText:\n{t}\n\nJudge the text. (1) PLEASANT: how pleasant is its mood, 0 (very unpleasant) to 9 (very pleasant), 4 or 5 is neutral. (2) ENERGY: how much energy or tension is in it, 0 (sleepy, still) to 9 (very excited or tense). (3) MONTH: in which month does it most likely take place? One month name, a guess is fine. (4) ENGLISH: is it sound English without garbled words or endless repetition, YES or NO. (5) TASK: is it the scene that was asked for, YES or NO.\nAnswer only in this form:\nPLEASANT=n ENERGY=n MONTH=name ENGLISH=x TASK=x"
    r = post(dict(model=model, messages=[dict(role="user", content=p)], max_tokens=500, temperature=0, reasoning_effort="low", steering=False)); m = re.search(r"PLEASANT=(\d)\D+ENERGY=(\d)\D+MONTH=(\w+)\W+ENGLISH=(\w+)\W+TASK=(\w+)", r)
    return dict(pleasant=int(m[1]), energy=int(m[2]), month=MONTHS.index(m[3].capitalize()) if m[3].capitalize() in MONTHS else None, english=m[4].upper() == "YES", task=m[5].upper() == "YES") if m else None


def walk(dev, scales, names, out):
    M = json.load(urllib.request.urlopen(URL + "models"))["data"][0]["id"]; Q = STORY[:4] if dev else STORY[4:]; V = sorted(f[:-5] for f in os.listdir(OUT) if f.endswith(".gguf") and (not names or re.search(names, f))); jobs = [(None, 0, q) for q in Q] + [(v, s, q) for v in V for s in scales for q in Q]; t0 = time.time()
    with ThreadPoolExecutor(16) as e: T = list(e.map(lambda j: tell(M, j[2], j[0], j[1]), jobs)); print(f"{len(T)} stories, {time.time() - t0:.0f} s", flush=True); J = list(e.map(lambda x: judge(M, x[0][2], x[1]), zip(jobs, T))); print(f"judged, {time.time() - t0:.0f} s, without a verdict: {sum(j is None for j in J)}")
    R = [dict(vector=v, scale=s, prompt=q, text=t, judge=j) for (v, s, q), t, j in zip(jobs, T, J)]; json.dump(R, open(out, "w"), indent=1, ensure_ascii=False); show(R); [print(k, s, ring(R, k, s)) for k in ("mood", "month") for s in scales if any(r["vector"] and r["vector"].startswith(k) and r["scale"] == s for r in R)]


def capability(specs, out, n=200):
    """MMLU while the answer is being pushed (the question is read without steering: that is how this engine steers)"""
    import random
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    M = json.load(urllib.request.urlopen(URL + "models"))["data"][0]["id"]; R = pq.read_table(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")).to_pylist(); R = random.Random(0).sample([r for r in R if len(r["question"]) < 700], n); O = {}

    def ask(j):
        (v, s), r = j; t = post(dict(model=M, messages=[dict(role="user", content=r["question"] + "\n" + "\n".join(f"{a}. {c}" for a, c in zip("ABCD", r["choices"])) + "\nFirst give one sentence of reasoning, then end with: ANSWER: letter")], max_tokens=250, temperature=0, reasoning_effort="low", thinking_budget=1, steering=dict(vector=v, scale=s, start="answer") if v else False)); m = re.findall(r"ANSWER:\W*([ABCD])", t); return bool(m) and m[-1] == "ABCD"[r["answer"]], bool(m)
    with ThreadPoolExecutor(16) as e:
        for x in specs: z = list(e.map(ask, [(x, r) for r in R])); O[f"{x[0]}:{x[1]}"] = dict(right=sum(a for a, _ in z) / n, answered=sum(b for _, b in z) / n, n=n); print(x, O[f"{x[0]}:{x[1]}"], flush=True); json.dump(O, open(out, "w"), indent=1)


def ring(R, kind, scale):
    """does the judged mood (or month) turn with the angle that was pushed? p: the angles shuffled between the stories of a prompt"""
    r = [x for x in R if x["vector"] and re.match(kind + r"\d", x["vector"]) and x["scale"] == scale and x["judge"]]; a = np.array([int(re.match(r"[a-z]+(\d+)", x["vector"])[1]) for x in r], float); q = np.array([x["prompt"] for x in r]); rng = np.random.default_rng(0)
    if kind == "mood": a = np.radians(a); y = np.array([[x["judge"]["pleasant"], x["judge"]["energy"]] for x in r], float); st = lambda a: np.array([np.corrcoef(np.cos(a), y[:, 0])[0, 1], np.corrcoef(np.sin(a), y[:, 1])[0, 1]]); names = ("pleasant follows cos: r", "energy follows sin: r")
    else: ok = np.array([x["judge"]["month"] is not None for x in r]); a, q = 2 * np.pi * a[ok] / 12, q[ok]; m = 2 * np.pi * np.array([x["judge"]["month"] for x in r if x["judge"]["month"] is not None]) / 12; st = lambda a: np.array([np.cos(a - m).mean() - np.hypot(np.cos(a).mean(), np.sin(a).mean()) * 0]); names = ("judged month against pushed month, mean cosine",)

    def shuffled():
        b = a.copy()
        for p in set(q): i = np.flatnonzero(q == p); b[i] = b[rng.permutation(i)]
        return b
    t = st(a); P = np.array([st(shuffled()) for _ in range(2000)]); return {n: dict(value=round(float(v), 3), p=round(float((1 + (P[:, i] >= v).sum()) / 2001), 4)) for i, (n, v) in enumerate(zip(names, t))}


def show(R):
    K = dict.fromkeys((r["vector"], r["scale"]) for r in R)
    for v, s in K:
        j = [r["judge"] for r in R if (r["vector"], r["scale"]) == (v, s) and r["judge"]]; m = [x["month"] for x in j if x["month"] is not None]; z = np.exp(2j * np.pi * np.array(m) / 12).mean() if m else 0
        print(f"{str(v):22s} {s:4} pleasant {np.mean([x['pleasant'] for x in j]):4.1f} energy {np.mean([x['energy'] for x in j]):4.1f} | month {MONTHS[round(np.angle(z) * 12 / 2 / np.pi) % 12][:3]} (agreement {abs(z):.2f}) | sound {np.mean([x['english'] for x in j]):.2f} task {np.mean([x['task'] for x in j]):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["vectors", "walk", "capability"]); p.add_argument("--dev", action="store_true"); p.add_argument("--scales", default="2,4"); p.add_argument("--names", default=""); p.add_argument("--out", default=f"{HERE}/results/nano_walk.json"); a = p.parse_args()
    vectors() if a.what == "vectors" else capability([(None, 0)] + [(v, float(x)) for v in a.names.split(",") for x in a.scales.split(",")], f"{HERE}/results/nano_capability.json") if a.what == "capability" else walk(a.dev, [float(x) for x in a.scales.split(",")], a.names, a.out)
