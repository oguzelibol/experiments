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
