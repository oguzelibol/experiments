# Predictions written before the runs they refer to

Each entry is added before its experiment is launched and is not edited afterwards. Outcomes are
reported in `THEORY.md`.

## P1. Combining the levers (48 people, written after rounds 1 and 2)

Single-lever results so far, as nearest-impostor separability d' and accuracy on 4 utterances
(mean of 2 seeds). The ceiling from the true styles is d' = 1.25, accuracy 0.997.

| Lever | d' | accuracy |
| --- | --- | --- |
| Baseline | 0.38 | 0.59 |
| S: bigger embedding (gate gains, 720 multipliers) | 0.58 | 0.78 |
| T: slow embedding (emb_lr 0.01) and averaging every round | 0.70 | 0.86 |
| anchor 1 | 0.42 | 0.66 |
| history 600 | 0.45 | 0.64 |

Two competing models for what happens when levers are combined:

- **Multiplicative.** Each lever multiplies d' independently, capped by the ceiling.
  S+T: 0.38 x 1.53 x 1.83 = 1.07, accuracy about 0.96.
  S+T+A (A = anchor 1 and history 600): 1.41, capped at 1.25, accuracy about 0.99.
- **Additive.** Each lever adds its own gain in d'.
  S+T: 0.38 + 0.20 + 0.32 = 0.90, accuracy about 0.93.
  S+T+A: 1.01, accuracy about 0.95.

My expectation: between the two, closer to additive, because S raises how much of a person the
embedding can hold while T raises how much of that capacity is actually used, and A overlaps
with T (both reduce noise in the embedding). Doubling the hidden size on top (d = 96) should add
a further gain of the size seen in round 1 (about +0.2 in d').

## P2. Population-wide averaging and a LoRA adapter as the embedding (written before the runs)

Asked by Oguz on 2026-12-05: average over the whole population instead of inside circles; use
a LoRA adapter (or the adapter itself) as the person embedding; keep one identical network for
everyone. Reference is the tuned setup at 48 people: accuracy on 4 utterances 0.96, on 1
utterance 0.58, nearest-impostor d' 0.905, efficiency 0.58; ceiling d' 1.25, accuracy 0.997 / 0.76.

What I knew when writing this: the tuned setup with `outer_mix = 1` (everyone moves all the way
to the circle leaders' mean) scored 0.95 with d' 0.94. A 20-round smoke test of the new code
(not the 200-round protocol) gave d' 0.69 for a rank-4 adapter against 0.38 for the multipliers,
with embedding distances on the same scale as before. Nothing else has been run.

Setup. `emb_sites = "loraR"`: every weight matrix W becomes W + B_p A. A is shared (part of the
network, trained and averaged). B_p is the person's embedding, 640 values per rank, starting at
0. Matching, the spring and identification use the flattened B_p. All runs use the tuned
timing (emb_lr 0.01, averaging every round), anchor 1 and history 600 unless stated.

- **P2a. Population-wide averaging, multipliers.** Accuracy within 0.02 of the tuned 0.96, d'
  between 0.90 and 0.97. Circle-specific weights carry nothing the embedding needs, so removing
  them neither helps nor hurts. Circles still form with the same purity, because the embeddings
  and the spring are untouched.
- **P2b. Adapter alone, ranks 1, 2, 4, 8, 16.** The simulated people differ by a full-rank
  32 x 32 change to their bigram table, so there is no small rank that captures a person; each
  extra rank captures roughly another 1/32 of it at the output layer, plus what the other sites
  add. So I expect d' to rise with rank through at least 8: rank 1 below the tuned multipliers
  (d' < 0.905), rank 4 above (about 1.0), ranks 8 to 16 at 1.05 to 1.15, with 8 -> 16 adding
  little or turning down because 10,240 values are then fitted from about 6,600 tokens of
  speech (the noise leak). Best rank: accuracy on 4 utterances >= 0.98, on 1 utterance >= 0.65.
  This revises what I told Oguz before working it through ("a middle rank, 2 to 4, should win").
- **P2c. Adapter plus multipliers** at ranks 4 and 8: within 0.03 in d' of the adapter alone.
  The adapter can already express most of what a multiplier does.
- **P2d. Adapter plus population-wide averaging** at ranks 4 and 8: a tie with circle-level
  averaging (within 0.02 accuracy), for the same reason as P2a.
- **P2e. The drift leak does not care what the embedding is.** A rank-4 adapter with the
  default timing (emb_lr 0.03, averaging every 10 rounds) loses most of the gain: d' below 0.6.
- **P2f. Circles.** Up to rank 4 the adapter embeddings form circles as cleanly as the
  multipliers (purity >= 0.9, about 4 circles). At rank 8 and above I expect fragmentation
  into many small circles, as happened with hidden size 96, because the distance between two
  large embeddings is dominated by noise and the clustering threshold is not rescaled.
- **P2g. Scale.** The best setup from above holds within 0.03 from 48 to 768 people, each size
  predicted from the one before with the same formula as in `scale.py`.

## P3. Follow-ups on the adapter embedding (written after P2's runs, before these)

P2e was wrong: a rank-4 adapter with the default timing kept d' at 0.92. So the adapter seems
far less sensitive to drift than the multipliers. Follow-ups, all rank 4 with tuned timing unless
stated (reference: d' 1.01 with circles, 1.06 population-wide):

- **Averaging every 10 / 50 rounds.** d' stays >= 0.9 at 10. At 50 it falls, but stays above
  0.7 (the multipliers fell to an accuracy of 0.30 at 50).
- **No averaging at all.** Accuracy with the averaged reader drops below 0.85: with nothing ever
  pulling the private networks together, some identity goes into them.
- **400 rounds instead of 200** (population-wide): d' rises to >= 1.10. Part of the remaining
  gap to the ceiling is that the shared network is still improving (its loss is 1.80 against a
  true 1.58).
- **Embedding learning rate 0.003 / 0.03**: both within 0.1 in d' of 0.01, neither better.
- **Anchor 20** (population-wide): identification within 0.05 in d'; the stronger spring makes
  hidden groups easier to read from distances (nearest neighbour in the same group more often).

## P4. Scale-up of the two new setups (written before the scale runs)

Chosen after P2 and P3 at 48 people. Both use one population-wide average every round.

- `tuned_pop`: the tuned multipliers with population-wide averaging.
- `lora4_pop`: a rank-4 adapter as the embedding, anchor 20, clustering threshold 0.8. At 48
  people this gave d' 1.03, accuracy 0.66 / 0.98 on 1 / 4 utterances and four clean circles.

Predictions for 48 -> 768 people (groups of 12, 2 seeds; each size is also predicted from the
one before by `scale.py`, in `results/scale_predictions.jsonl`):

- `tuned_pop` tracks the tuned setup at every size: accuracy on 4 utterances within 0.02
  (0.96 -> 0.94), and the number of circles equals the number of hidden groups.
- `lora4_pop` stays above the tuned setup at every size on 1 utterance (by 0.05 or more) and on
  d' (by 0.08 or more), and loses no more than 0.03 on 4 utterances from 48 to 768.
- Circles from the adapter: the nearest neighbour is in the same hidden group for >= 95% of
  people at every size. Clustering at threshold 0.8 recovers the hidden groups (purity >= 0.9,
  circle count within 25% of the group count) up to 192 people; at 384 and 768 I am less sure,
  because single-linkage clustering starts to chain groups together when there are many groups.

## P5. A three-level adapter: personal, circle, population (written before the runs)

Oguz, 2026-12-05: if population-wide averaging is best, do circles matter at all? His
hypothesis is that circles let us differentiate people better. Proposal: half of the adapter
personal, half shared by the circle, the rest of the network shared by everyone.

Setup. `circle_rank = c`: the last c rank components of everyone's adapter are averaged inside
their circle at every averaging step, so circle members share them; the other components stay
personal; the network and the shared half of the adapter are population-wide. The embedding is
still the whole adapter, so matching, the spring and circle formation are unchanged. "p + c"
below means p personal and c circle components. Everything else is `tuned_adapter.json`.

What I knew: a 60-round smoke test of 2 + 2 ran without errors and its circles settled on the 4
hidden groups by round 60. References at 48 people: 4 + 0 gives d' 1.03 and 0.66 / 0.98 on 1 / 4
utterances.

- **2 + 2 against 4 + 0** (Oguz's proposal, same total size): a tie, within 0.04 in d'. The
  hard impostors are in a person's own circle, and inside a circle the shared part cancels, so
  only the 2 personal components separate them. Against that, those components no longer have
  to carry the group's style.
- **2 + 2 against 2 + 0**: better by 0.03 or more in d', because the circle part takes over the
  group's style and is estimated from 12 people's speech instead of one.
- **4 + 4 against 4 + 0**: a small gain, +0.02 to +0.06 in d', for the same reason. **Against
  8 + 0**: better, because 8 personal components overfit (efficiency above 1) and 4 + 4 should not.
- **4 + 2**: between 4 + 0 and 4 + 4.
- **Circles** match the 4 hidden groups in every p + c run and stay stable, because sharing a
  part of the embedding pulls members together.
- So my expectation is that circles help differentiation a little through less noise, not a
  lot: within a circle the personal part still does all the work.

## P6. Is the circle part's gain real, and is it larger when speech is scarce? (written after P5's first 10 runs)

First result of P5 (2 seeds): 4 + 4 and 4 + 2 give d' 1.06 against 1.03 for 4 + 0, with no gain
in accuracy on 1 utterance. A 0.03 difference cannot be told from noise with 2 seeds, so every
setting is rerun with 4 more seeds (6 in total), and 4 + 0 is added to the same sweep.

- **With 6 seeds** the d' gain of 4 + 4 over 4 + 0 stays between 0 and +0.05, and accuracy on 1
  utterance stays within 0.01. That is: sharing part of the adapter inside a circle does not
  hurt, and helps differentiation only marginally when each person has 600 utterances.
- **With only 150 utterances stored per person**, the circle part should matter more, because it
  is estimated from the whole circle's speech while the personal part has a quarter of the
  data: 4 + 4 beats 4 + 0 by 0.05 or more in d'.

## P7. Population size x circle size x utterances (written before the runs)

Oguz, 2026-12-05: run scaling experiments over different population sizes and numbers of
circles, and vary the number of utterances ("lower is better, but it is fine to wait for more
data"). The grid (`grid.py`): 96, 192 and 384 people, each in hidden groups of 6, 12, 24 and 48
(so 2 to 64 circles), plus 768 people in groups of 12 and 48. Two setups: the best one (adapter
with 4 personal components, "4 + 0") and the three-level adapter ("4 + 4"). Each run is
evaluated every 50 rounds on 1, 2, 4, 8 and 16 utterances, so accuracy is also measured against
how much each person has said so far. 2 seeds, 52 runs.

The numeric prediction for every cell was written to `results/grid_predictions.jsonl` before
any run: the true styles of that exact population, with every impostor's separability shrunk
by one factor (0.85) fitted only on the 48-person, 4-group reference. On the reference it gives
0.65 / 0.987 on 1 / 4 utterances against a measured 0.66 / 0.977, so I expect it to run about
0.01 high on 4 utterances.

- **H7a. Circle size decides accuracy; population size and the number of circles do not.** At a
  fixed circle size, accuracy on 1 utterance is the same within 0.03 from 96 to 768 people, and
  within 0.015 on 4 utterances.
- **H7b. Bigger circles are harder, by a predictable amount.** On 1 utterance: about 0.75 in
  circles of 6, 0.65 in 12, 0.54 in 24, 0.43 in 48. On 4 utterances: 0.99, 0.98, 0.97, 0.95.
  Every cell lands within 0.04 (1 utterance) and 0.02 (4 utterances) of its prediction.
- **H7c. Utterances needed.** 8 utterances are enough for 99% in every cell, including circles
  of 48 among 768 people. 4 utterances reach 95% in every cell. 2 utterances reach 90% only in
  circles of 6.
- **H7d. Speech needed before a person can be found.** Accuracy at 50, 100, 150 and 200 rounds
  (about 200, 400, 600 and 800 utterances said per person): most of the final accuracy on 4
  utterances is there by round 100 (within 0.03 of the final value), and 1 utterance keeps
  improving to the end.
- **H7e. The three-level adapter ties the all-personal one in every cell and at every round**
  (within 0.02 on 1 utterance). This is the test of Oguz's hypothesis that circles help
  differentiation: if he is right, 4 + 4 should pull ahead somewhere, most plausibly early in
  training or in large circles, where the circle part is estimated from the most speech.
- **H7f. Circles found = hidden groups** for 4 or more groups (purity >= 0.95, count within 10%).
  With 2 groups of 48 I expect trouble: half of all pairs are then inside a group, the median
  distance that the clustering threshold is scaled by drops, and groups may break up. If the
  circles break, the 4 + 4 setup loses its circle part there.

## P8. Listen until confident (written before its runs; the grid at 96 to 384 people was finished)

"Lower is better, but it is fine to wait for more data" describes a stopping rule, not a fixed
number of utterances: after each utterance, name the best candidate if it leads the runner-up
by a margin (in nats of log-likelihood), otherwise keep listening. `evaluate.sequential`
measures this; `grid.py --sequential` runs it for 96 people in circles of 6, 12, 24 and 48. The
per-cell predictions (same shrunken-true-styles model as P7) are in
`results/sequential_predictions.jsonl`.

- With a margin of 6 the right person is named at least 99% of the time in every circle size,
  after 2.5, 3.0, 3.5 and 3.8 utterances on average for circles of 6, 12, 24 and 48. A fixed
  number of utterances needs 8 for the same accuracy.
- With a margin of 4: about 98%, after 2.1 to 3.2 utterances.
- Each cell's average number of utterances lands within 0.5 of its prediction, and its
  accuracy within 0.02. The model's log-likelihoods are not perfectly calibrated (an adapter of
  rank 4 exaggerates differences slightly), so I expect the measured accuracy at a given
  margin to come in a little under the prediction.
