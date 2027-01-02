# Where the night ended (for whoever takes over)

Brief: nine hours of own research, 2027-01-02, 00:16:30 to 09:16:30 UTC. Nothing pushed (the brief asks for a separate word). Log with every prediction: `phase3-overnight.md`; report: `phase3-overnight-report.md`; short form: README section 20.

- Best edit: one fixed vector per value head on a person's words, whole prompt read clean, memory changed once ("late"), 5 nats. "mean, weighed by head" (224 head weights from ratings) and "recipe, 16 heads" (no ratings). Share of the written motive .94 for both over 160 untouched stories; facts -.7 and -2.3 points against unedited.
- Not near-lossless by the tolerances set beforehand (passed once, missed once); on natural prose -7 to -9 points of facts.
- A wish can be set before the event: asked about it, .82 of the written motive, turning with the event.
- Withdrawal: inconclusive. Behaviour: no ruler that the written motive moves enough.
- Spent and not to be used again as a final test: the 40 families of `phase3/night/final.py`, the 16 pieces of prose.
- Texts are in `data/phase3/*/night/` (not in git); numbers in `results/phase3/*/night/`.
- Written but never run: edit-and-mend (`n12`), cross-talk matrix (`n26`), one token only (`n5`), cut prose (`n10c`), withdrawal at 12 nats (`n8b`), large fit (`n3m`, `n4b`), several strengths (`n18`).
- To repeat the confirmation: `python -m phase3.night.run Qwen/Qwen2.5-7B-Instruct fin1 final n3 "channel, mean;recipe, 16 heads;mean, weighed by head;mean difference" 5,12 20 1 4 final`, then `phase3.night.judge ... fin1 full`, `phase3.night.verdict ... fin fin1,fin2`. Vectors: `phase3.night.directions pairs`, `phase3.night.recipe`.
