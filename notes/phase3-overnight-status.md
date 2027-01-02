# State of the night run (for whoever resumes it)

Updated 01:33 UTC. Start 00:16:30, hard deadline 09:16:30 UTC, consolidation from 08:30. Log: `phase3-overnight.md`. Report: `phase3-overnight-report.md`.

- **Runner:** `phase3/night/queue.sh` on a text file of commands in the scratchpad (`n/q`); append lines while it runs, `touch n/q.stop` ends it.
- **Done:** N1, N2, costs by clause, word ratings, N3 geometry, N11 choosing baseline, N13 (context kernel: dropped), N14 (own cloze gradient: positive control failed), N15 and N16 (few value heads carry it, slopes only).
- **Running:** N4 (11 edits at equal nats, in writing), then N5 placement, readout, n3m (more families) and refit, N6a, n4p, N7r, N7. See the queue file.
- **Next:** read `n3_geom.json`; `directions` with the best ridge; `weigh`; N4 (`run MODEL n4 n4 n3 3`), judge, table, law, single, lexicon, `foretell`; second round `n3b`; N7 concepts; N5 placement; N6b; N8; N10; N9 on OLMo.
- **Untouched until the last confirmation:** `final.py`: FINAL (40 families) and the last 8 of PROSE.
- **Not to be committed:** `results/phase3/Qwen2.5-0.5B-Instruct/` holds smoke tests with made-up ratings; delete at the end.
