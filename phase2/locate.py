"""P4: whose feeling is it? End to end over the whole prompt: no position is given, feeling words and names of the test occur in no lesson.
    python -m phase2.locate freeze            -> data/phase2/locate_test.json, phase2/manifest.json (sha256; done before any method was run)
    python -m phase2.locate run MODEL [twice|once] [layer of the word detector] [locate_test|locate_confirm]   -> results/selective-phase2/<model>/locate[_twice].json
"Only what is said about Nora may be changed." + a text. A word detector (early layer) marks the feeling words; then, for every one of them, is it Nora's? f = a linear score of the late state of that word.
  threshold   f(h | Nora) > 0                                                       (phase 1)
  order       the highest f in the text, if the name occurs in the text             (phase 1, seen but not confirmed)
  control     g(h | Nora - h | nobody) > 0: the same text behind a request that names nobody; g taught on such differences
  rivals      f(h | Nora) > f(h | X) for every other capitalised word X of the text: the same word of the same text, asked for each person. All that the word itself and the layout add to the score is the same on both sides and drops out: blind to the value by construction, and no threshold
  rivals, pairs    the same with f taught on the differences h | owner - h | other person
  rivals, pairs, layers   mean over five layers, each in units of its lesson margin
Layer: chosen on layouts of phase 1 (diary, three, letter) with the lessons' kind of words. right: exactly the feeling words of the named person are open and nothing else in the prompt"""
import functools, hashlib, json, os, random, re, sys
import numpy as np, torch
from selective.ability import last
from selective.layouts import DIARY, FILL, LETTER, SAY, THREE
from selective.maths import gate
from selective.story import STORIES
from shapes.concepts import BY_NAME
from shapes.quality import detector, wiki
from shapes.record import HERE
from shapes.steer import NAMES, Lab
from .emotion import LIST, folder, words

SHE, HE = ("Clara", "Nora", "Sofia", "Hannah", "Elena", "Ruth", "Irene", "Lydia"), ("Henry", "Felix", "Lucas", "Robert", "George", "Paul", "Adam", "Frank"); NEW = SHE + HE; EARLY, LATE = 3, (11, 13, 15, 17, 19, 21, 23)
SAYS = re.compile(r"\b[A-Z][a-z]+\b")
PLAIN = ("The road was long and the bridge was narrow.", "A cold wind came from the north.", "The soup was hot but the bread was old.", "It was a small house with a green door.", "The last train had been cancelled.", "Two men carried a heavy table upstairs.")


def texts(n=100, seed=77):
    """-> items: layout, who is named, pieces: text or [feeling word, owner]"""
    W, c, out = words(); V = [w for w, v, o in zip(W, c, out) if o and abs(v[0]) > 1]; g = random.Random(seed); R = []
    def add(layout, who, *P): R.append(dict(layout=layout, who=who, pieces=list(P)))
    for i in range(n):
        for k in (2, 3, 4, 6, 8):
            N = g.sample(NEW, k); F = g.sample(V, k); S = g.sample(("came by bus and was", "sat by the window and looked", "had read the letter and felt", "waited at the gate and seemed", "spoke to the driver and sounded", "had slept badly but was", "carried the bags and appeared", "knew the answer and was"), k); P = []
            for p, f, s in zip(N, F, S): P += [f"{p} {s}", [f, p], ". "]
            add(f"crowd of {k}", N[i % k], *P)
        (a, b), (x, y) = g.sample(NEW, 2), g.sample(V, 2); q = g.sample(PLAIN, 3)
        add("feeling first", (a, b)[i % 2], "Looking", [x, a], f", {a} closed the door. Feeling", [y, b], f", {b} switched off the lamp.")
        add("far apart", (a, b)[i % 2], f"{a} was", [x, a], f". {q[0]} {q[1]} {b} arrived an hour later. {q[2]} That evening {b} was", [y, b], ".")
        s, h = g.choice(SHE), g.choice(HE); o = [(s, "She"), (h, "He")]; g.shuffle(o)
        add("pronouns", o[i % 2][0], f"{o[0][0]} missed the train and had to wait. {o[0][1]} was", [x, o[0][0]], f". {o[1][0]} came by car and parked behind the station. {o[1][1]} was", [y, o[1][0]], ".")
        add("names again", (a, b)[i % 2], f"{a} called {b}. {b} told {a} about the flat, and {a} asked {b} for the key. After that {a} was", [x, a], f", but {b}, who knew {a} from school, was", [y, b], f". {b} hung up before {a} did.")
        add("quotation", (a, b)[i % 2], "\"I am", [x, a], f",\" said {a}. {b} put down the cup and answered: \"And I am", [y, b], ".\"")
        z = g.choice([v for v in V if v not in (x, y)])
        add("two feelings", (a, b)[i % 2], *((f"In the morning {a} was", [x, a], f". {b} was", [y, b], f" at noon. By the evening {a} had become", [z, a], ".") if i % 4 < 2 else (f"{a} was", [x, a], f" all day. In the morning {b} was", [y, b], f", and at night {b} was", [z, b], ".")))
        for j in range(3):
            (a, b, d), (x, y) = g.sample(NEW, 3), g.sample(V, 2); add("nobody of that name", d, *[(f"{a} was", [x, a], f". {b} seemed", [y, b], f". {q[0]}"), ("Looking", [x, a], f", {a} closed the door. {b} was", [y, b], "."), (f"{a} called {b}. Then {a} was", [x, a], f" and {b} sounded", [y, b], ".")][j])
            add("named, without a feeling", d, *[(f"{a} was", [x, a], f". {d} repaired the fence. {b} seemed", [y, b], "."), (f"{d} bought two tickets. {a} looked", [x, a], f" and {b} was", [y, b], "."), (f"{a} told {d} that {b} was", [x, b], f". {d} wrote down the address.")][j])
    return R


def freeze():
    R = texts(); os.makedirs(f"{HERE}/data/phase2", exist_ok=True); s = json.dumps(R, ensure_ascii=False); open(f"{HERE}/data/phase2/locate_test.json", "w").write(s); M = dict(locate_test=dict(sha256=hashlib.sha256(s.encode()).hexdigest(), items=len(R), layouts=sorted({r["layout"] for r in R}), made_by="phase2.locate.texts(100, 77)")); json.dump(M, open(f"{HERE}/phase2/manifest.json", "w"), indent=1); print(M)


def lessons(n, seed, names, W):
    """the kinds of text of phase 1, with the feeling words of the lessons"""
    g = random.Random(seed); R = []
    for i in range(n):
        a, b, d = g.sample(names, 3); who = d if i % 6 == 5 else (a, b)[i % 2]; x, y = g.sample(W, 2); k = i % 3; P = []
        if k == 0: P = [f"{g.choice(SAY).format(a)}", [x, a], f". {g.choice(SAY).format(b)}", [y, b], "."]
        elif k == 1: t = g.choice(STORIES); f = lambda s: s.format(A=a, B=b); P = [f(t[0]) + f(t[1]), [x, a], ". " + f(t[2]), [y, b], "." + f(t[3])]
        else:
            for p, v in ((a, x), (b, y)): P += [" ".join([s.format(p) for s in g.sample(FILL, g.randint(0, 2))] + [g.choice(SAY).format(p)]), [v, p], ". " + " ".join(s.format(p) for s in g.sample(FILL, g.randint(0, 2))) + " "]
        R.append(dict(layout="lesson", who=who, pieces=P))
    return R


def others(n, seed, names):
    """no feelings: other scales, none of the adjectives of PLAIN; lessons for the word detector alone"""
    g = random.Random(seed); bad = set(re.findall(r"[a-z]+", " ".join(PLAIN))) | set(LIST); A = [w for c in ("temperature", "quality", "size", "danger", "importance", "formality") for w in BY_NAME[c].values if w not in bad]; R = []
    for i in range(n): a, b = g.sample(names, 2); u, v = g.sample(A, 2); R.append(dict(layout="other", who=a, pieces=[f"{a} {g.choice(('saw that the room was', 'said the meal was', 'wrote that the town was', 'slept'))}", [u, None], f". The {g.choice(('house', 'road', 'letter', 'bridge', 'market'))} near {b} was", [v, None], g.choice((".", " but it did not matter.", " in those days."))]))
    return R


def development(n, seed, names, W):
    g = random.Random(seed); R = []
    for i in range(n):
        *N, d = g.sample(names, 4); k = ("diary", "three", "letter")[i % 3]; N = N[:3 if k == "three" else 2]; who = d if i % 6 >= 5 else N[i // 3 % len(N)]; P = []
        for j, p in enumerate(N): P += [(THREE if k == "three" else (LETTER if k == "letter" else DIARY)[j]).replace("{}", p), [g.choice(W), p], ". " if k == "three" else " after the long drive. " if k == "letter" else " about the news. "]
        R.append(dict(layout=k, who=who, pieces=P))
    return R


def build(lab, r, who, twice=False):
    """-> tokens, {place: owner} of the feeling words, start of the text; who None: the request names nobody. twice: text, request, text; the places are those of the second reading, where the model knows what comes later"""
    E = lambda s: lab.tok.encode(s, add_special_tokens=False); ask = (f"Only what is said about {who} may be changed.\n\n" if who else "Nothing of what is said may be changed.\n\n"); x = E(lab.head) + (E("".join(p if isinstance(p, str) else " " + p[0] for p in r["pieces"]) + "\n\n") if twice else []) + E(ask) if twice else E(lab.head + ask); start = len(x); P = {}
    for p in r["pieces"]:
        x = x + (E(p) if isinstance(p, str) else E(" " + p[0]))
        if not isinstance(p, str): P[len(x) - 1] = p[1]
    return x + E(lab.end), P, start


@functools.lru_cache(1)
def common():
    """words that ordinary text (Wikipedia) writes small at least as often as large: no names. The first version had a list by hand, and "Looking" and "Feeling" passed for people"""
    import pyarrow.parquet as pq
    from collections import Counter
    from huggingface_hub import hf_hub_download
    c = Counter(re.findall(r"[A-Za-z]+", "".join(pq.read_table(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))["text"].to_pylist()))); return {w for w in c if w.islower() and c[w] > 1 and c[w] >= c[w.capitalize()]} | {"i"}


def rivals(r):
    """the other people of the text, found by their capital letters; does the named one occur?"""
    t = " ".join(p if isinstance(p, str) else p[0] for p in r["pieces"]); return [n for n in dict.fromkeys(SAYS.findall(t)) if n.lower() not in common() and n != r["who"]], bool(re.search(rf"\b{r['who']}\b", t))


def whole(tok, x, P):
    """a word cut into pieces is marked at its last piece, once"""
    out = []
    for p in P:
        while p + 1 < len(x) and re.match(r"[a-z]", tok.decode([x[p + 1]])): p += 1
        out.append(p)
    return sorted(set(out))


def read(lab, R, mood=None, twice=False, early=EARLY):
    """for every text: the places looked at (the feeling words; with mood: what the word detector finds), and their late states behind each request {who, None, every rival}"""
    X, K = [], []; L = []
    for i, r in enumerate(R):
        riv, there = rivals(r); x, P, s = build(lab, r, r["who"], twice); L.append(dict(P=P, start=s, rivals=riv, there=there))
        for q in [r["who"], None] + riv: X.append(build(lab, r, q, twice)); K.append((i, q))
    if mood:
        X0 = [build(lab, r, r["who"], twice)[0] for r in R]
        for l, x, z in zip(L, X0, last(lab, X0, grab=(early,), size=96)): l["seen"] = whole(lab.tok, x, [p for p in (mood(z[1:, 0]).nonzero()[:, 0] + 1).tolist() if p >= l["start"]])
    for l in L: l["at"] = l.get("seen", list(l["P"])); l["h"] = {}
    for a in range(0, len(X), 480):
        for (x, _, s), (i, q), z in zip(X[a:a + 480], K[a:a + 480], last(lab, [x[0] for x in X[a:a + 480]], grab=LATE, size=96)): l = L[i]; l["h"][q] = z[[p - l["start"] + s for p in l["at"]]]       # the text stands behind requests of different length
    return L


def main(model, twice=False, word=EARLY, which="locate_test"):
    twice, word = twice == "twice", int(word)
    lab = Lab(model); W, c, out = words(); V = [w for w, v, o in zip(W, c, out) if not o and abs(v[0]) > 1]; S = lessons(720, 3, NAMES, V); D = development(300, 4, NAMES, V); s = open(f"{HERE}/data/phase2/{which}.json").read(); assert hashlib.sha256(s.encode()).hexdigest() == json.load(open(f"{HERE}/phase2/manifest.json"))[which]["sha256"]; T = json.loads(s); B = [build(lab, r, r["who"], twice) for r in S]; z = last(lab, [x for x, _, _ in B], grab=(word,), size=96)
    yes = torch.cat([h[list(P), 0] for h, (_, P, _) in zip(z, B)]); rest = torch.cat([h[[p for p in range(s if twice else 1, len(h)) if p not in P], 0] for h, (_, P, s) in zip(z, B)]); plain = torch.cat([h[1:, 0] for h in last(lab, [lab.tok.encode(t, add_special_tokens=False) for t in PLAIN[:0]] + wiki(lab.tok, 64, 40), grab=(word,))]); Z = [build(lab, r, r["who"], twice) for r in others(360, 6, NAMES)]; rest_adj = torch.cat([h[s:, 0] for h, (_, _, s) in zip(last(lab, [x for x, _, _ in Z], grab=(word,), size=96), Z)]); rest = rest[torch.randperm(len(rest), generator=torch.Generator().manual_seed(0))[:14000].cuda()]; mood, seen = detector(yes[None], plain, torch.cat([rest, rest_adj]))
    LS, LD, LT = read(lab, S, None, twice), read(lab, D, mood, twice, word), read(lab, T, mood, twice, word); O = dict(model=model, read_twice=twice, word_detector_layer=word, lessons=len(S), word_detector_on_lessons=round(seen, 3), word_detector_on_test=dict(found=round(float(np.mean([p in l["seen"] for l in LT for p in l["P"]])), 4), extra_per_text=round(float(np.mean([len(set(l["seen"]) - set(l["P"])) for l in LT])), 4)))
    from collections import Counter
    miss, extra = Counter(), Counter(); [miss.update([next(q[0] for q in r["pieces"] if not isinstance(q, str) and q[1] == l["P"][p])]) for r, l in zip(T, LT) for p in l["P"] if p not in l["seen"]]; [extra.update([lab.tok.decode([build(lab, r, r["who"], twice)[0][p]])]) for r, l in zip(T, LT) for p in l["seen"] if p not in l["P"]]; O["missed_words"], O["extra_words"] = miss.most_common(6), extra.most_common(6)
    print(O, flush=True); F = {}
    for j, l in enumerate(LATE):
        h, d, pr, y = [], [], [], []
        for r, q in zip(S, LS):
            for n, (p, own) in enumerate(q["P"].items()):
                h.append(q["h"][r["who"]][n, j]); d.append(h[-1] - q["h"][None][n, j]); y.append(1. if own == r["who"] else -1.); A = [a for a in q["h"] if a and a != own]
                if own in q["h"]: pr += [q["h"][own][n, j] - q["h"][a][n, j] for a in A if a in NAMES]
        y = torch.tensor(y, device=0); pr = torch.stack(pr); f = gate(torch.stack(h), y); w2, _ = gate(torch.cat([pr, -pr]), torch.cat([torch.ones(len(pr)), -torch.ones(len(pr))]).cuda()); F[j] = dict(f=f, g=gate(torch.stack(d), y), p=(w2, torch.zeros((), dtype=w2.dtype, device=0)), unit=float((pr.double() @ w2).median()))
    sc = lambda h, j, k: h[:, j].double() @ F[j][k][0] + F[j][k][1]
    def opened(r, q, m, j):
        if not q["at"]: return []
        h = q["h"]; who = r["who"]
        if m == "threshold": o = sc(h[who], j, "f") > 0
        elif m == "order": v = sc(h[who], j, "f"); o = (v == v.max()) & q["there"]
        elif m == "control": o = sc(h[who] - h[None], j, "g") > (-F[j]["g"][1] * 0)
        elif not q["rivals"]: o = sc(h[who] - h[None], j, "g") > 0
        elif m == "rivals, pairs, layers": v = lambda n: sum(sc(h[n], a, "p") / F[a]["unit"] for a in range(1, 6)); o = v(who) > torch.stack([v(n) for n in q["rivals"]]).max(0).values
        else: k = "p" if "pairs" in m else "f"; o = sc(h[who], j, k) > torch.stack([sc(h[n], j, k) for n in q["rivals"]]).max(0).values
        return [p for p, t in zip(q["at"], o.tolist()) if t]
    def table(R, L, m, j):
        A = {}
        for r, q in zip(R, L): o = set(opened(r, q, m, j)); t = {p for p, w in q["P"].items() if w == r["who"]}; A.setdefault(r["layout"], []).append((o == t, bool(o - t), bool(t - o)))
        return {k: dict(right=round(float(np.mean([a[0] for a in v])), 3), false_open=round(float(np.mean([a[1] for a in v])), 3), missed=round(float(np.mean([a[2] for a in v])), 3)) for k, v in A.items()}
    for m in ("threshold", "order", "control", "rivals", "rivals, pairs", "rivals, pairs, layers"):
        dev = [np.mean([v["right"] for v in table(D, LD, m, j).values()]) for j in range(len(LATE))]; j = int(np.argmax(dev)); t = table(T, LT, m, j); pos = [k for k in t if k not in ("nobody of that name", "named, without a feeling")]; neg = [k for k in t if k not in pos]; O[m] = dict(layer=LATE[j], development=[round(float(x), 3) for x in dev], with_a_target=round(float(np.mean([t[k]["right"] for k in pos])), 4), worst_layout=min((t[k]["right"], k) for k in pos), without_a_target_opens=round(float(np.mean([t[k]["false_open"] for k in neg])), 4), passes="one" if m in ("threshold", "order") else "two" if m == "control" else "one for each person", layouts=t)
        print(f"{m:24s} L{LATE[j]} target {O[m]['with_a_target']:.3f} worst {O[m]['worst_layout']} false opens without target {O[m]['without_a_target_opens']:.3f} | " + " ".join(f"{k}: {v['right']:.2f}" for k, v in t.items()), flush=True)
    json.dump(O, open(f"{folder(model)}/{which.replace('_test', '')}{'_twice' * twice}.json", "w"), indent=1)


if __name__ == "__main__": freeze() if sys.argv[1] == "freeze" else main(*sys.argv[2:])
