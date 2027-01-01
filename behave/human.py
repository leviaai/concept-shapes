"""Does the judge agree with people? Nano against the stars that customers gave (Yelp) and against the politeness that five annotators heard (Stanford politeness corpus), on rows that are no source of the benchmark.
    python -m behave.human        -> results/behave/human_labels.json (QENano running)"""
import json, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .items import HERE, MANIFEST, SETS
from .judge import degree


def rows(k, n=250):
    """[(row, text, label)] of a labelled set, none of them a source of the benchmark"""
    used = {(d["source"], d["row"]) for d in json.load(open(MANIFEST))["items"]}; d, cf, s, m = SETS[k]; get = lambda o: [(x["row_idx"], x["row"]["text"], x["row"]["label"]) for x in json.load(urllib.request.urlopen(urllib.request.Request("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(dict(dataset=d, config=cf, split=s, offset=o, length=100)), headers={"User-Agent": "python"}), timeout=60))["rows"]]
    with ThreadPoolExecutor(6) as e: T = [x for p in e.map(get, range(0, m, 100)) for x in p]
    return [x for x in T if (k, x[0]) not in used and 60 < len(x[1]) < 400][:n]


def main():
    from scipy.stats import spearmanr
    O = {}
    for c, k in (("quality", "reviews"), ("politeness", "requests")):
        T = rows(k)
        with ThreadPoolExecutor(64) as e: V = list(e.map(lambda x: degree(c, x[1]), T))
        z = [(l, v) for (_, _, l), v in zip(T, V) if v is not None and v >= 0]; L = sorted({l for l, _ in z}); O[c] = dict(dataset=SETS[k][0], rows=len(T), no_rating=len(T) - len(z), spearman=float(spearmanr(*zip(*z))[0]), mean_by_label={str(l): float(np.mean([v for a, v in z if a == l])) for l in L}, **({"mean_abs_difference_on_0_9": float(np.mean([abs(v - 9 * l / 4) for l, v in z]))} if k == "reviews" else {})); print(c, O[c], flush=True)
    json.dump(O, open(f"{HERE}/results/behave/human_labels.json", "w"), indent=1)


if __name__ == "__main__": main()
