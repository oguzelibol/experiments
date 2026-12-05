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
