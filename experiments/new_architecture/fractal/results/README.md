# Fractal network results: Tiny Shakespeare, 2M bytes, seed 0 (CPU, 2026-12-10)

Same protocol as `sample_efficiency/results/tinyshakespeare_2M` (batch 16 x 128, 977 steps).
All fractal runs: d=256, 4 layers, 3/9/27/81 copies, 94.8M stored / 3.26M active params.

| run | averaging | final bpb | AULC | deepest-layer copies used (of 81) |
|---|---|---|---|---|
| tinyGPT baseline | n/a | **2.681** | **4.905** | n/a |
| fractal_lam0 | none | 3.298 | 5.127 | ~14 |
| fractal_lam0.01 | depth, 0.01/step | 3.135 | 5.302 | ~13 |
| fractal_lam0.1 | depth, 0.1/step | 2.755 | 4.961 | ~28 |
| fractal_lam0.3 | depth, 0.3/step | 2.713 | 4.938 | ~60 |
| fractal_lam1.0 | depth, re-tied every step | 2.712 | 4.934 | ~65 |
| fractal_sib_lam0.1 | siblings only, 0.1/step | 2.867 | 5.656 | ~15 |

![curves](curves_2M.png)

## Read
- Monotone in averaging strength: the more the copies are tied, the closer to baseline. No
  setting beats the baseline at this budget (single seed; differences < ~0.03 bpb are noise).
- Without strong averaging, a copy at depth n sees ~1/3^(n+1) of the tokens, so it is
  data-starved; this is the opposite of what a sample-efficiency architecture wants.
- Selectors collapse: entropy at depths 2-3 drops to ~0.01-0.2 nats and only 13-17 of the 81
  deepest copies stay in use at low averaging (the load-balance loss at 0.01 doesn't stop it).
- Low/sibling-only averaging gives transient loss spikes around 50k tokens (copies diverging
  while the selectors flip), visible in the curve.
- Sibling-only averaging is worse than depth-wide at the same lam: copies under different
  parents never share information.

## Ideas not yet tried
- Average *updates* (gradients) across a depth instead of weights, so every token trains every
  copy a little (closer to shared weights + per-branch deltas).
- Parameterise copies as shared weight + small low-rank delta per branch (cheap, and the
  "pull together" becomes weight decay on the delta).
- Multi-epoch / data-limited regime (`--unique-limit`), where extra capacity might help.
