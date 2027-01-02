# State of the night (for whoever takes over) - updated 2027-01-02 00:30 UTC

Deadline 2027-01-02 09:16 UTC; consolidation from 08:30. Log: notes/phase3-overnight.md. Rules: no push without being asked; local commits at milestones; texts never into git.
Queue: `phase3/night/queue.sh /tmp/claude-0/s/235443935815/scratchpad/n/q` (add lines to that file; log beside it in q.log; touch q.stop to end it).
Code: phase3/night/{engine,stories,final,configs,run,judge,score,geom,directions,deeds}.py; tests/test_phase3_night.py.
Chain: run (texts, nats) -> judge (ratings) -> run table; score (gradients) -> geom -> directions -> config n4.
Final sets not to be touched before the last confirmation: phase3/night/final.py FINAL and PROSE.
