# Selective steering, phase 2

From checkpoint `cb87722`, 2027-01-01. Brief: towards lossless control of one concept of one person. Code `phase2/`, numbers `results/selective-phase2/`. Predictions are written before the runs; exploratory and confirmatory results are kept apart.

Taken over from the brief and found in `results/selective/.../story.json`: three places across the emotional middle move a text by 1.54 points, on one side of it by 0.53; literal replacement does the same (1.50, 0.48); the other person moves by 0.43 on average without sign.

## Predictions

| | Question | Script | Prediction |
|---|---|---|---|
| P1 | Where does the jump in the middle come from: the word list, the judge, or the model? | `phase2/emotion.py words` | The list: human ratings (Warriner 2013) have the same gap (indifferent 4.3, content 6.7). The models' own ratings are steeper still: under 15 % of ~100 words are rated between 3.5 and 5.5. In the states the place of a word follows human valence better than a mere sign does |
| P2 | Is the state of a feeling word one line, or polarity and intensity? h = mu + pU + iV + piW against lines, quadratic surfaces, pieces, a smooth map; held-out WORDS | same | Valence and arousal together explain at least 1.3 times the variance of held-out words that valence alone explains; the product term adds little |
| P3 | h' = h + m(target) - m(current) with a learned map m: does it reach words never seen, in pleasantness AND intensity, better than a vector and than moving along valence alone? | `phase2/emotion.py steer` | Two coordinates halve the error in intensity at equal pleasantness; half or more of the way to the unseen word's answers |
| P4 | Whose feeling is it, with no position given, new names, new feeling words, eleven layouts and two kinds of text without a target? | `phase2/locate.py` (texts frozen in `phase2/manifest.json` before the first run) | Comparing the SAME word behind requests for each person beats every rule inside one request: above 97 % right with a target, under 2 % false openings without one. The fixed threshold stays under 75 %, the order inside the text under 90 % and fails for a named person without a feeling |
