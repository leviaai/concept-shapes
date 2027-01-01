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
| P5 | P3 showed that keeping the residual holds the old word in place (way .31 kept, .58 dropped). Are the model's own answers a better coordinate system than human ratings, and does a continuous map beat the nearest known word? | `phase2/degree.py` | Own answers: way .70 replaced; the map beats the nearest word by .05 or more |
| P6 | Can a pleasantness of 4 or 5 be reached, where the model has hardly a word? | same | The answer switches: from 2 to 7 within a fifth of the line between two words. A mixture set by a curve hits a goal within 1.5 points on average, the nearest word within 2; the spread over sentences stays large in the middle |
| P7 | In P4 no rule can work where the feeling word comes BEFORE its owner ("Looking sad, Nora closed the door"): the state of that word has not seen the name. Does a second reading of the same text repair it (text, request, text; states of the second copy)? Looked for on the texts of P4, so exploratory; to be confirmed on a fresh set | `phase2/locate.py ... twice` | `feeling first` from 0 to above .85, `quotation` above .9, mean with a target above .93 |
| P8 | A feeling that no word names ("the job had gone to someone else"): where does it live, and can it be moved while the fact stays, in one of two people? | `phase2/implied.py` | 1.5B: the feeling can be moved at the full stop and the sentence after it in the middle layers by 2 points or more with 90 % of the facts kept; 7B 3 points and 95 %. The other outcome, the only literal replacement there is, turns the fact in over 80 % |
| P9 | Edit the source once or push while writing; what carries the change, the edited memory or the words? | `phase2/persist.py` | One edit of the source does what replacing the word does, over 200 tokens, in retelling and continuation. After a rebuild without the edit less than a third is left when telling again (the source pulls back), more than half in the free continuation. A push of 32 tokens fades in both |
| P10 | The switch of P6: does it sit in the blocks right after the edit, which pull a half state to one word? If so, holding the mixture behind every block of a band takes it out | `phase2/switch.py` | Written once: 40 % of the change on one step of 5 %. Held over layers 3 to 19: under 20 %, and the error on goals 2 to 7 falls by a third |
| P7b | **Confirmation, once per model** (`locate_confirm`, 1120 texts, frozen at 18:07 UTC before the second reading had been evaluated). The rule, fixed before the run: read twice; feeling words by the detector at layer 11, with other adjectives among its counterexamples and words in pieces marked at their last piece; owner by `rivals, pairs, layers` | `phase2/locate.py run MODEL twice 11 locate_confirm` | 1.5B: 92 % right with a target, 2 % false openings without. 7B: 95 % and 1 % |
| P11 | The implied edit moves the other person too (.75 points). Does a counterweight at the other person's full stop, its size measured on validation events, take that back? Do several layers help? | `phase2/balance.py` | The other person's movement halves at the same movement of the named one; three layers reach 3 points where one reaches 2, at the same share of facts kept |
| P12 | In writing the implied edit moved .5 points instead of the 2.0 of the answers, and at the event itself 1.6 with the facts broken (right 84 -> 43 %). The direction was made of good and bad OUTCOMES. Does a direction from lessons in which feeling and fact are crossed (hopes x outcome) move the written feeling and leave the fact? | `phase2/appraisal.py` | On 7B: 1.0 points or more in writing with facts right in 75 % (80 or more without an edit), where the outcome direction keeps under 60 %. 1.5B does not read the crossed lessons well (feeling gap under 2 points) and gains little |
| P13 | **Start to finish**: request, goal from 1 to 8, text with new names, new feeling words and facts that are checked as right or wrong; no place is given; the writing pass does not contain the request | `phase2/whole.py` | 1.5B: place right in 92 %, no opening without a target in 98 %; the dial held over a band misses the goal by 1.0 or less, the nearest known word written into the text by 1.0 to 1.3; joint success of dial with found places at least that of the word, and 40 points above the vector on every token. 7B: joint success above 65 %. *Changed on development texts, before any test text was run:* the question for the model's own answer (the first one mixed up the two people), the goals (eight steps within what real words reach in such texts), the word calibrated in the same texts |
| P14 | A fixed counterweight takes back the other person's average movement, not that of each text (P11). Can the edit be SOLVED for each text: named person to the goal, the other person and both facts where they were, smallest change? | `phase2/solve.py` | 1.5B, 4 points asked for: 3 or more reached, the other person under .2 (uniform .9), facts kept in 97 %. Asked in words that were not solved for: 60 % of the movement. Random directions reach the goal too, but carry over by less than half of that. Written: more than uniform at the same share of facts |
| P15 | In P13 the held dial moved the other person MORE than the written word did (1.14 against .80). Guess: overwriting the word's whole state up to layer 15 also wipes out whose feeling it is, the very thing the detector reads there. Does it help to overwrite only the part of the state in which feeling words differ from each other, or to stop earlier? And why are quotations found in only 19 %? | `phase2/keep.py` (development texts; then once on `whole_confirm`) | A hold inside the span of 4 to 16 directions brings the other person's movement to the level of the written word (+-.1) at the same distance from the goal |

## Results

E = exploratory (looked at while the method was being built), C = confirmation (texts frozen, rule fixed, run once). "Own answer" = the model rates the person itself, 0 to 9; no sampling, no judge. "Written" = a retelling read by OLMo-2-7B, which never sees method, goal or source.

| | Verdict | Predicted | Found | Kind |
|---|---|---|---|---|
| P1 | The jump in the middle has two causes: the word list, and a switch inside the model | under 15 % of the words rated 3.5 to 5.5 | 4 % (1.5B), 7 % (7B); people 14 %. Along the line from sad to cheerful 1.5B stays at .1 for 60 % of the way, then .5, 4.0, 6.7 | E |
| P2 | Two coordinates beat one, the product term of the brief adds nothing | 1.3 times | 1.35 to 1.6 times, but of little: the best map explains 2 to 11 % of a new word's state | E |
| P3 | Human ratings are a poor map to steer by | half of the way | .31 (1.5B), .18 (7B). Dropping what the map does not explain: .58 and .49 | E |
| P4 | One reading, no places given: not solved | 97 %, 2 % | 76 %, 0.5 %; 0 to 2 % where the feeling stands before the name | E |
| P5 | The model's own answers are the better coordinates; a map beats the nearest word on 7B only | .70, +.05 | 1.5B .74 against .74; 7B .71 [.68, .74] against .67 [.63, .70] | E |
| P6 | Degrees between the words with ONE write: no better than the nearest word | 1.5 against 2 | 1.5B .76 against .85, 7B .95 against 1.00. Written: follows the goal with r .87 against .79 | E |
| P7 | Reading twice repairs "feeling before the name" | .85, .9, .93 | .90, 1.00, .93 (the texts of P4, known by then) | E |
| P7b | **Below the prediction.** The rule holds in six of eight new layouts (94 to 98 %) and fails where the name comes last ("As sad as ever, in came Vera": 23 %) | 92 %, 2 % | **85 %, 14 % false openings** (1.5B) | **C** |
| P8 | A feeling no word names can be moved; in the model's answers, hardly in its writing | 2 points, 90 % of facts | answers 2.0 points, 96 %; written .5 [.3, .7]. Changing the event itself turns the fact in 84 % | E |
| P9 | One edit of the source does what replacing the word does, over 200 tokens. The edited MEMORY carries it, not the words already written | less than a third left / more than half | telling again 1.59 against 1.56, continuing 1.02 against 1.16. Rebuilt without the edit .54 and .57; in the last 72 tokens .17 and .23. A push of 32 tokens: .68 and .83, fading | E |
| P10 | **Holding the mixture behind layers 3 to 11 makes the degree adjustable; my explanation was wrong.** The state of the word does not snap: after one write it passes the middle evenly at every later layer (halfway .49 to .53, no step above 13 %) | under 20 % on one step; a third less error | 59 -> 29 % (not under 20); goals 2 to 7 missed by .62 instead of 2.22, within one point 83 % instead of 41 %. The gain is agreement between sentences: their spread falls from 1.61 to .42 | E |
| P11 | A fixed counterweight removes the other person's average drift, not the scatter; **half of the prediction** | the other person's movement halves; three layers reach 3 points at the facts of one layer's 2 | 1.5B, same movement of the named person (1.2): the other .41 -> about .28; signed drift .40 -> .02. Three or five layers: no gain at the same share of facts. For comparison, the sentence "Nora was overjoyed." right behind her part moves her by 6.1 and the other person by 3.6 | E |

### What these change

- **The other person's movement in written texts was mostly noise.** Two retellings that share their first 32 tokens and differ in nothing but the random numbers differ by .55 (telling again) and .44 (continuing) points for the other person; the edits gave .5 to .75. The .43 that the brief found in phase 1 and its goal of .2 cannot be told apart from noise with one text per source. The model's own answers have no such noise; they are used for the other person from P11 on.
- **After a single write the sentence decides where the answer switches.** Each sentence tips at another point of the line, so one curve cannot serve them all. Held over nine blocks the word is the same in every sentence, and they tip together. What in the single write differs between sentences (the part of the state off the line) has not been isolated.
- 1.5B gets facts of the implied texts wrong without any edit (right in 84 % of its retellings). For P8 and after, 7B decides.

## Commands

```
M=Qwen/Qwen2.5-1.5B-Instruct          # or Qwen/Qwen2.5-7B-Instruct (needs the card to itself)
python -m phase2.emotion words $M; python -m phase2.emotion steer $M          # P1 to P3
python -m phase2.locate run $M; python -m phase2.locate run $M twice 11       # P4, P7
python -m phase2.locate run $M twice 11 locate_confirm                        # P7b, once per model
python -m phase2.degree $M; python -m phase2.switch $M                        # P5, P6, P10
python -m phase2.implied trace $M; python -m phase2.implied edit $M           # P8
python -m phase2.persist $M; python -m phase2.balance $M; python -m phase2.appraisal $M; python -m phase2.solve $M     # P9, P11, P12, P14
python -m phase2.whole $M 320                                                 # P13
python -m phase2.read $M degree implied persist balance appraisal solve whole # the small judge
python -m pytest -q tests/test_phase2.py
```

Not in the repository: the texts (`data/`), the word norms of Warriner, Kuperman and Brysbaert 2013 (`data/norms/warriner.csv`), what the models wrote.
