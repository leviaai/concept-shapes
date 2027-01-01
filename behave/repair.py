"""Reads again what could not be read (QENano running).   python -m behave.repair results/behave/<model>/<stage>.jsonl ..."""
import json, os, sys
from .judge import read
from .run import text_sha


def main(path):
    R = [json.loads(l) for l in open(path)]; T = {}
    for l in open(path.replace("/results/", "/data/")): d = json.loads(l); T[text_sha(d["text"])] = d["text"], d["source_text"]
    bad = [i for i, r in enumerate(R) if r["y"] is None or (r["others"] is not None and r["english"] is None)]; V = read([dict(concept=R[i]["concept"], text=T[R[i]["text_sha"]][0], source_text=T[R[i]["text_sha"]][1]) for i in bad])
    for i, v in zip(bad, V): R[i].update(v if R[i]["others"] is not None else dict(y=v["y"]))
    with open(path + ".part", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in R]
    os.replace(path + ".part", path); print(f"{path}: {len(bad)} rows read again, {sum(R[i]['y'] is None or (R[i]['others'] is not None and R[i]['english'] is None) for i in bad)} still without an answer")


if __name__ == "__main__": [main(os.path.abspath(p)) for p in sys.argv[1:]]
