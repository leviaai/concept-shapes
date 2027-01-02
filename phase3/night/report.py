"""Markdown tables of the last confirmation from the verdict files.
    python -m phase3.night.report MODEL NAME[,NAME..]"""
import json, sys
from shapes.record import HERE
from phase2.emotion import short


def main(model, names):
    for n in names.split(","):
        O = json.load(open(f"{HERE}/results/phase3/{short(model)}/night/{n}_verdict.json")); ci = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
        print(f"\n**{n}**\n\n| arm | swing of A | share | other person | facts right | facts against open motive | nats | pairs of texts the right way | passes |\n|---|---|---|---|---|---|---|---|---|")
        for a, o in O.items(): print(f"| {a} | {ci(o['swing'])} | {o['share'][0]:.2f} | {ci(o['other'])} | {o['facts_right']:.3f} | {ci([100 * v for v in o['facts_against_open']])} | {'' if not o['nats'] else round(sum(o['nats']) / 2, 1)} | {o['one_text_right']:.2f} | {', '.join(k for k, v in o['passes'].items() if v) or 'none'} |")


if __name__ == "__main__": main(*sys.argv[1:])
