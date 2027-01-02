# State of the night run (for whoever resumes it)

Updated 01:47 UTC. Start 00:16:30, hard deadline 09:16:30 UTC, consolidation from 08:30. Log: `phase3-overnight.md`. Report: `phase3-overnight-report.md`.

- **Runner:** `phase3/night/queue.sh` on a text file of commands in the scratchpad (`n/q`); append lines while it runs, `touch n/q.stop` ends it. `n/q.log` says which line is running.
- **Done:** N1, N2, costs by clause, word ratings, N3 geometry, N11 choosing baseline, N13 (context kernel: dropped), N14 (own cloze gradient: positive control failed), N15 and N16 (few value heads carry it, slopes only), N4 written (by word ratings the five-head edit beats the old block by 1.7 to 2 x at equal nats).
- **Running:** judging of N4. Then in the queue: trace, N20 (mediation), N5 placement, readout, n3m + refit, N6a, n4p, N7r, N7, foretell, second judge, N10, N10c, N8, N18, N9 (OLMo as the subject).
- **To be queued by hand:** N19 (aiming; needs the gain from N4, lines in `n/n19.lines`), N6b (only tasks that pass the gate of .40 in N6a), last confirmation (`last`, `last_plain`, `last_y11`, prose final half; freeze the edit first).
- **Untouched until the last confirmation:** `final.py`: FINAL (40 families) and the last 8 of PROSE.
- **Not to be committed:** `results/phase3/Qwen2.5-0.5B-Instruct/` holds smoke tests with made-up ratings; delete at the end.
