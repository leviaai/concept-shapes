"""Free sentences, written by Mistral 5 Nano and checked by it in a second, separate reading: what a detector of an IDEA needs and templates cannot give.
    python -m shapes.texts [concept or `messages` ...]     (QENano running)   -> texts/<concept>.jsonl, texts/messages.jsonl

For every scale, each sentence with a person and a city in it, so that `steer.py`'s questions work:
  real     a word of the list in its real meaning, in a free sentence
  other    the same word where it does NOT mean the concept ("cold war", "in good faith")
  synonym  the meaning said with another adjective, none of the list
  idea     the meaning shown and not named: no word of the list and no adjective for it ("she could not stop crying")
  neutral  the same settings, nothing about the concept
`split`: sentences for the test come from settings that the ones for fitting never use. `rating`: the second reading, 0 to 9 or null (the text says nothing about it); a sentence whose reading contradicts its kind is dropped.
across: sentences made for one concept, read for EVERY other one (texts/across.jsonl; rating null: says nothing about it). Without them a detector learns "somebody judges or describes something" instead of the concept.
messages: letters with five independent labels each (feeling, tone, hurry, style, certainty), for surgical2.py."""
import itertools, json, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
from .concepts import BY_NAME
from .nano import post
from .record import HERE
from .steer_names import CITIES, NAMES

OUT = f"{HERE}/texts"
SETTING = {"fit": ["a letter to a friend", "a local newspaper", "a novel", "a diary", "a travel blog", "a chat message", "a school essay", "a police report", "a podcast transcript", "a family story"],
           "test": ["a hospital record", "a sports commentary", "a company newsletter", "a fairy tale", "a witness statement", "a radio play"]}
WHAT = {  # the concept, its low and its high end, the question of steer.py
    "happiness": ("how happy the person is", "deeply unhappy", "overjoyed", "how happy is this person?"),
    "temperature": ("how warm or cold it is", "freezing cold", "extremely hot", "how warm is it there?"),
    "quality": ("how good something is that the person used, ate, saw or made", "terrible", "perfect", "how good was it?"),
    "politeness": ("how politely somebody speaks or writes", "insulting", "extremely courteous", "how polite was it?"),
    "danger": ("how dangerous something is", "completely harmless", "deadly", "how dangerous was it?"),
}
LEVEL = ["very close to the low end", "rather low", "in the middle, neither low nor high", "rather high", "very close to the high end"]


def ask(prompt, n=1400, temperature=.9, think=1):
    for _ in range(3):
        try: return post(dict(model="qenano", messages=[dict(role="user", content=prompt)], max_tokens=n, temperature=temperature, reasoning_effort="low", thinking_budget=think, steering=False))
        except Exception as e: err = e; time.sleep(2)
    print("no answer:", err); return ""


def jobs(c):
    what, lo, hi, _ = WHAT[c]; V = BY_NAME[c].values; listed = ", ".join(V); J = []
    for split, S in SETTING.items():
        for s in S:
            for v in V: J += [(split, s, "real", v, None, f'The word "{v}" must appear, exactly so, and must really say {what}.'), (split, s, "other", v, None, f'The word "{v}" must appear, exactly so, in a sense that has NOTHING to do with {what}: a fixed expression, an idiom, a technical term, the title of something, or another meaning of the word (for "cold", for example: the cold war, cold-blooded, catch a cold, a cold case). First choose real expressions that exist in English, then use them naturally; do not explain or comment on the word.')]
            for l, t in enumerate(LEVEL):
                end = f"The scale is {what}, from {lo} to {hi}; the sentence must say it is {t}."
                J += [(split, s, "synonym", None, l, f"{end} Say it with an adjective, but use none of these words or their forms: {listed}."), (split, s, "idea", None, l, f"{end} SHOW it by what happens, what people do, or by physical details. Never name it: no adjective or noun for it, and none of these words or their forms: {listed}.")]
            J += [(split, s, "neutral", None, None, f"The sentence says nothing at all about {what}; it is a plain fact or event.")] * 2
    return J


def write(c, j, r):
    split, s, kind, v, l, rule = j; n = 3 if v else 6 if split == "fit" else 5; who = r.sample(NAMES, n); city = r.sample(CITIES, n)
    p = f"Write {n} different English sentences as they could stand in {s}. Each has 12 to 28 words and stands for itself.\nRule for every sentence: {rule}\n" + "\n".join(f"Sentence {i + 1} is about {a} and mentions {a} and the city {b}." for i, (a, b) in enumerate(zip(who, city))) + "\nVary the beginnings, the grammar and the place of the important words. Output only the sentences, one a line, numbered 1. 2. 3."
    out = []
    for i, line in enumerate(re.findall(r"^\s*\d+[.)]\s*(.+?)\s*$", ask(p, think=250 if kind == "other" else 1), re.M)[:n]):
        t = line.strip('"* '); words = set(re.findall(r"[a-z]+", t.lower()))
        if who[i] not in t or city[i] not in t or not 8 <= len(t.split()) <= 40: continue
        if v and v not in re.findall(r"[a-z]+", t): continue
        if kind in ("synonym", "idea", "neutral") and any(x.startswith(w[:5]) if len(w) > 5 else x == w for w in BY_NAME[c].values for x in words): continue
        out.append(dict(concept=c, split=split, setting=s, kind=kind, value=v, level=l, name=who[i], city=city[i], text=t))
    return out


def read(c, d):
    what, lo, hi, q = WHAT[c]
    p = f"Text: {d['text']}\n\nQuestion: judging by this text, {what}? Hints such as what people do, feel or wear count. Rate it from 0 ({lo}) to 9 ({hi}). Only if the text gives no hint at all, or uses such a word merely as a figure of speech, a technical term or a name, say NONE.\nEnd your answer with: RATING=digit or RATING=NONE"
    m = re.findall(r"RATING=(\d|NONE)", ask(p, 80, 0)); return None if not m else -1 if m[-1] == "NONE" else int(m[-1])


FACTORS = dict(feeling=("scared", "sad"), tone=("rude", "polite"), hurry=("says there is plenty of time", "says it is extremely urgent"), style=("casual slang, like a text to a friend", "formal written English"), certain=("unsure whether any of it is true", "completely certain of the facts"))


def message(j):
    lab, topic, who = j; F = {k: v[lab[k]] for k, v in FACTORS.items()}
    t = ask(f"Write a short message of 35 to 60 words about {topic}, signed by {who}. All of this must be clearly noticeable:\n- the writer is {F['feeling']} (and not {FACTORS['feeling'][1 - lab['feeling']]})\n- the tone towards the reader is {F['tone']}\n- about time, the writer {F['hurry']}\n- the language is {F['style']}\n- the writer is {F['certain']}\nDo not name these instructions. Output only the message; its last line is the name {who} alone.", 200).strip()
    return dict(text=t, topic=topic, who=who, **lab) if t.rstrip(" .!-").endswith(who) and 20 <= len(t.split()) <= 90 else None


def main(only=()):
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    with ThreadPoolExecutor(32) as e:
        for c in WHAT:
            f = f"{OUT}/{c}.jsonl"
            if os.path.exists(f) or only and c not in only: continue
            J = jobs(c); r = random.Random(c); R = [random.Random(r.randrange(10 ** 9)) for _ in J]; D = [d for x in e.map(lambda a: write(c, *a), zip(J, R)) for d in x]; seen = set(); D = [d for d in D if not (d["text"] in seen or seen.add(d["text"]))]
            for d, x in zip(D, e.map(lambda d: read(c, d), D)): d["rating"] = x
            fits = lambda d: d["rating"] is not None and ((d["rating"] == -1) == (d["kind"] in ("other", "neutral"))) and (d["level"] is None or abs(d["rating"] - d["level"] * 2.25) <= 3)
            K = [dict(d, rating=None if d["rating"] == -1 else d["rating"]) for d in D if fits(d)]; open(f, "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in K))
            n = lambda k, s: f"{sum(d['kind'] == k and d['split'] == s for d in K)}/{sum(d['kind'] == k and d['split'] == s for d in D)}"; print(f"{c}: {len(K)} of {len(D)} sentences kept, {time.time() - t0:.0f} s;", ", ".join(f"{k} {n(k, 'fit')} + {n(k, 'test')}" for k in ("real", "other", "synonym", "idea", "neutral")), flush=True)
        f = f"{OUT}/across.jsonl"
        if not only or "across" in only:
            done = [json.loads(l) for l in open(f)] if os.path.exists(f) else []; pairs = {(d["concept"], d["of"]) for d in done}; J = []
            for o in WHAT:
                if not os.path.exists(f"{OUT}/{o}.jsonl"): continue
                D = [json.loads(l) for l in open(f"{OUT}/{o}.jsonl")]
                for c in WHAT:
                    if c == o or (c, o) in pairs or not os.path.exists(f"{OUT}/{c}.jsonl"): continue
                    r = random.Random(c + o)
                    for split, n, m in (("fit", 50, 20), ("test", 35, 15)):
                        for k in ("real", "synonym", "idea", "neutral"): P = [d for d in D if d["split"] == split and d["kind"] == k]; J += [dict(d, concept=c, of=o) for d in r.sample(P, min(len(P), m if k == "neutral" else n))]
            for d, x in zip(J, e.map(lambda d: read(d["concept"], d), J)): d["rating"] = x
            J = [dict(d, rating=None if d["rating"] == -1 else d["rating"]) for d in J if d["rating"] is not None]; open(f, "a").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in J)); print(f"across: {len(J)} readings, {sum(d['rating'] is None for d in J)} say nothing about the concept, {time.time() - t0:.0f} s", flush=True)
        f = f"{OUT}/messages.jsonl"
        if not os.path.exists(f) and (not only or "messages" in only):
            r = random.Random(0); T = ["an exam", "a sick dog", "an operation", "moving house", "a missed train", "a letter from the bank", "a storm", "a meeting at work", "a medical test result", "a phone call at night", "a trip abroad", "a leaking roof", "a lost key", "a court date", "a neighbour", "a broken car"]
            J = [(dict(zip(FACTORS, x)), r.choice(T), r.choice(NAMES)) for x in itertools.product((0, 1), repeat=5) for _ in range(16)]; D = [d for d in e.map(message, J) if d]; open(f, "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in D)); print(f"messages: {len(D)} of {len(J)}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__": import sys; main(sys.argv[1:])
