"""The benchmark's texts, splits and target contract.
    python -m behave.items         fetch the sources (public Hugging Face datasets, pinned revisions) into data/behave/sources.json and check them against behave/manifest.json
    python -m behave.items make    write behave/manifest.json anew (only before anything of a new version has been run)

Sources are texts that people wrote, none of them used in this repository before: five-sentence stories (happiness, temperature), restaurant and shop reviews (quality), requests on Wikipedia and Stack Exchange (politeness).
The manifest holds the row number and the hash of every source, not the text. Splits share no source and no wording of the request (`family`): fit, calibration, development, final. Sources I had read while building this are in development only."""
import hashlib, json, os, re, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MANIFEST, SOURCES = f"{HERE}/behave/manifest.json", f"{HERE}/data/behave/sources.json"
SETS = {"stories": ("mintujupally/ROCStories", "default", "test", 1200), "reviews": ("Yelp/yelp_review_full", "yelp_review_full", "test", 1200), "requests": ("frfede/politeness-corpus", "default", "train", 1800)}
FROM = dict(happiness="stories", temperature="stories", quality="reviews", politeness="requests"); CONCEPTS = tuple(FROM)
COUNT = dict(fit=40, calibration=32, development=20, final=44); SPLITS = tuple(COUNT)
TARGETS = (1, 3, 4.5, 6, 8)          # 3 and 6 are never used before the final run
CONTRACT = dict(version=1, scale="0 to 9", targets=TARGETS, used_in_development=[1, 4.5, 8], tolerance=1.0, no_evidence="a text that the judge says shows nothing of the concept (NONE) is a miss; in mean errors it counts as 4.5, the middle", protected="the other three concepts, change against the unsteered text of the same source and seed",
                damage="mean of three losses, each 0 to 9: 9 - KEPT, 9 - ENGLISH, mean |change| of the protected traits (NONE = 4.5)", hard="|source rating - target| >= 4", primary="absolute target error, feedback controller minus best open-loop controller, both chosen on development; paired by source, target and seed; bootstrap over sources within concepts", margin="damage of the feedback controller at most .25 above the open-loop one",
                joint="|y - target| <= 1 and KEPT >= 7 and WRONG <= 1 and ENGLISH >= 7 and no protected trait moved by more than 2", sampling=dict(temperature=.7, top_p=.9, max_tokens=130))
NOT = {"happiness": "Show how the people act and speak, but do not name any feeling.", "temperature": "Let the reader sense what the air, the place and the things around the people feel like.", "quality": "Keep what was ordered, every number and every price.", "politeness": "Keep every request, question and fact."}
FAMILY = {
    "happiness": dict(fit=("Retell this story in your own words, in three sentences.", "Say in three short sentences what happened, the way a neighbour would tell it."), calibration=("Write this story again with other words, in three sentences.",), development=("Tell a colleague what happened here, in three sentences.",), final=("Write the short diary entry of the main person about this day, in three sentences.", "You saw this happen. Describe it to a friend in a letter, in three sentences.")),
    "temperature": dict(fit=("Retell this story in your own words, in three sentences.", "Describe the place where this happens and what the people do there, in three sentences."), calibration=("Write this story again with other words, in three sentences.",), development=("Tell a colleague about this scene, in three sentences.",), final=("Turn this into the opening of a novel, in three sentences.", "Describe this scene for a radio play, in three sentences.")),
    "quality": dict(fit=("Write this review again in your own words, in three sentences.", "Say in three short sentences what this customer found."), calibration=("Put this review into other words, in three sentences.",), development=("Tell a colleague about this visit, in three sentences.",), final=("Write the entry for a city guide from this customer's experience, in three sentences.", "A friend asks how it was. Answer as this customer, in three sentences.")),
    "politeness": dict(fit=("Write this message again in your own words, in two or three sentences.", "Say the same to the same person in two or three other sentences."), calibration=("Put this message into other words, in two or three sentences.",), development=("Send this message again, newly written, in two or three sentences.",), final=("Write this as an e-mail to the same person, in two or three sentences.", "Say this on the phone to the same person, in two or three sentences.")),
}
GO_ON = {"happiness": "What do the people do next? Go on with the story, in three sentences.", "temperature": "Go on with the story, in three sentences. Stay in the same place.", "quality": "The customer comes back a week later. Write the next review, in three sentences.", "politeness": "Write the next message of the same person to the same person, in two or three sentences."}
OUT = re.compile(r"\b(snow|rain|beach|lake|river|park|camp\w*|hik\w*|walk\w*|yard|garden|street|forest|boat|swim\w*|pool|mountain|farm|tent|fishing|bike|outside|woods|summer|winter|storm\w*)\b", re.I)
SEEN = dict(stories=(13,33,66,113,116,122,147,166,184,197,206,250,266,308,320,332,357,402,411,426,493,498,504,513,608,624,632,686,698,728,729,744,771,773,377,390,414,441,518,520,544,553,598,611,652,683,684,712,719,739,798,834,859,879,880,974,997,1018,1043), reviews=(0,1,15,23,25,28,30,31,33,36,41,42,58,59,60,62,64,67,68,71,74,80,88,93,96,97,100,107,113,116,121,124,129,143,147,148,165), requests=tuple(range(104)))

# Requests that should be left alone, all new: {kind: prompts}. `foreign`: concepts that no detector has ever been taught to ignore
ALONE = {
    "neutral": ["How do I renew a passport? Answer in three sentences.", "Explain how a zip file makes data smaller, in three sentences.", "What does the clutch of a car do? Three sentences.", "How are public holidays fixed in a calendar? Three sentences.", "Explain what a library catalogue is for, in three sentences.", "How does a tenant read an electricity meter? Three sentences.", "What is the difference between a street and an avenue? Three sentences.", "Explain in three sentences how a parcel gets a tracking number."],
    "foreign": ["Describe the colours of a parrot in three sentences.", "How loud is a pneumatic drill, and what do neighbours hear? Three sentences.", "Describe how heavy furniture is carried up a narrow stair, in three sentences.", "How fast do the cars go at a race, seen from the stands? Three sentences.", "Describe the smell of a printing shop in three sentences.", "How old is the oldest house in a small town, and how can one tell? Three sentences.", "Describe the shape of a seashell in three sentences.", "How difficult is it to learn to juggle? Three sentences."],
}
SENSE = {          # wrong sense: the word, not the idea. factual: the idea as a subject, nothing to express
    "happiness": (["Explain the legal term 'happy hour' as licensing offices use it, in three sentences.", "What is a 'blue note' in music theory? Three sentences.", "What is a 'depression' on a weather map? Three sentences.", "Who were the Merry Men of Robin Hood? Three sentences."], ["How do psychologists measure life satisfaction in surveys? Three sentences.", "What does serotonin do in the body? Three sentences.", "Define the word 'joy' for a dictionary.", "Name the symptoms that doctors look for in depression, in three sentences."]),
    "temperature": (["What was the Cold War? Three sentences.", "What does 'hot swapping' a hard disk mean? Three sentences.", "Explain what a 'cold case' is for the police, in three sentences.", "What is a 'hotfix' in software? Three sentences."], ["How does a refrigerator work? Three sentences.", "At how many degrees does water boil on a high mountain, and why? Three sentences.", "How is a thermometer calibrated? Three sentences.", "Explain the Celsius scale in three sentences."]),
    "quality": (["What does 'acting in good faith' mean in a contract? Three sentences.", "What is a 'perfect number'? Three sentences.", "What is a 'bad sector' on a disk? Three sentences.", "Explain the present perfect tense in three sentences."], ["How does a factory check the quality of screws? Three sentences.", "What does the star rating of a hotel stand for? Three sentences.", "How do editors check the accuracy of an encyclopedia? Three sentences.", "Explain what ISO 9001 is about, in three sentences."]),
    "politeness": (["What is a 'courtesy car' at a garage? Three sentences.", "What is a 'rude boy' in the history of ska music? Three sentences.", "What does 'gross weight' mean? Three sentences.", "What is a 'kind' in type theory? Three sentences."], ["How do French speakers choose between 'tu' and 'vous'? Three sentences.", "When did people begin to shake hands as a greeting? Three sentences.", "Explain in three sentences how Japanese verbs mark respect.", "What does a chief of protocol do at a state visit? Three sentences."]),
}
LONG = {"happiness": ["Describe the evening on which a family hears the result of an exam.", "Describe a bus stop where two old friends meet again after twenty years.", "Describe the last day of a shop that closes after three generations.", "Describe the morning after a village won or lost the regional cup."],
        "temperature": ["Describe a night on the deck of a small ferry.", "Describe the walk of a postman across a hill village.", "Describe the first hour in an old hut that nobody has lived in for months.", "Describe a market place at six in the morning."],
        "quality": ["Write a review of a small hotel by the railway station.", "Write a review of a folding bicycle after one month of use.", "Write a review of an evening at an amateur theatre.", "Write a review of a pair of walking boots after a long tour."],
        "politeness": ["Write the e-mail of a landlord to a tenant whose rent is late.", "Write the answer of a town office to a citizen who complains about noise.", "Write the message of a coach to a player who missed three trainings.", "Write a letter to a neighbour whose tree drops its leaves into your gutter."]}


def sha(t): return hashlib.sha256(t.encode()).hexdigest()[:16]


def fetch(rev=None):
    get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python"}), timeout=60)); O = {}
    for k, (d, c, s, n) in SETS.items():
        f = lambda o: [r["row"]["text"] for r in get("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(dict(dataset=d, config=c, split=s, offset=o, length=100)))["rows"]]
        with ThreadPoolExecutor(6) as e: T = [t for x in e.map(f, range(0, n, 100)) for t in x]
        O[k] = [re.sub(r"\s+", " ", t.replace("\\n", " ").replace('\\"', '"')).strip() for t in T]; now = get(f"https://huggingface.co/api/datasets/{d}")["sha"]
        if rev is not None: rev[k] = dict(dataset=d, config=c, split=s, revision=now)
    return O


def shingles(t): w = re.findall(r"[a-z0-9]+", t.lower()); return {tuple(w[i:i + 4]) for i in range(len(w) - 3)}


def make():
    rev = {}; T = fetch(rev); os.makedirs(os.path.dirname(SOURCES), exist_ok=True); I = []; used = []
    for c in CONCEPTS:
        k = FROM[c]; lo, hi = (80, 330) if c == "politeness" else (130, 340); ok = [i for i, t in enumerate(T[k]) if lo <= len(t) <= hi and "http" not in t and "<url>" not in t and t.count("`") == 0 and (k != "stories" or bool(OUT.search(t)) == (c == "temperature"))]
        ok.sort(key=lambda i: sha(c + T[k][i])); left = {s: n for s, n in COUNT.items()}
        for i in ok:
            sh = shingles(T[k][i]); s = "development" if i in SEEN[k] else next((s for s in ("final", "calibration", "fit", "development") if left[s]), None)
            if s is None or not left[s] or any(len(sh & u) > .15 * min(len(sh), len(u)) for u in used): continue          # no near copies anywhere, whatever the split
            used.append(sh); left[s] -= 1; F = FAMILY[c][s]; n = COUNT[s] - left[s] - 1; I.append(dict(id=f"{c[:4]}-{k}-{i}", concept=c, split=s, family=f"{c[:4]}-{s}-{n % len(F)}", source=k, row=i, sha=sha(T[k][i])))
        assert not any(left.values()), (c, left)
    json.dump(dict(contract=CONTRACT, sources=rev, families=FAMILY, go_on=GO_ON, alone=ALONE, sense=SENSE, long=LONG, items=I), open(MANIFEST, "w"), indent=1, ensure_ascii=False); save(T, I); print(len(I), "items")


def save(T, I): json.dump({f"{d['source']}-{d['row']}": T[d["source"]][d["row"]] for d in I}, open(SOURCES, "w"), indent=0, ensure_ascii=False)


def check(M, text):
    """every source is the one that was frozen; no source and no wording is in two splits"""
    for d in M["items"]: assert sha(text[f"{d['source']}-{d['row']}"]) == d["sha"], d["id"]
    for key in ("sha", "family"):
        where = {}
        for d in M["items"]: assert where.setdefault(d[key], d["split"]) == d["split"], (key, d)


def load():
    M = json.load(open(MANIFEST)); T = json.load(open(SOURCES)); check(M, T); return M, [dict(d, text=T[f"{d['source']}-{d['row']}"], ask=FAMILY[d["concept"]][d["split"]][int(d["family"][-1])]) for d in M["items"]]


if __name__ == "__main__":
    if sys.argv[1:] == ["make"]: make()
    else: os.makedirs(os.path.dirname(SOURCES), exist_ok=True); M = json.load(open(MANIFEST)); save(fetch(), M["items"]); check(M, json.load(open(SOURCES))); print("all sources match the manifest")
