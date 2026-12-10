# Fractal branching selector network

Oguz's idea (2026-12-10): every layer branches into 3, each of those into 3, and so on; a
selector picks one branch at each level, so depth `n` has `3^(n+1)` copies of the layer to
train. Copies at the same depth are "the same layer", so they are continually averaged
toward each other: the selection-driven gradients pull them apart, the averaging pulls them
together.

## Implementation (`model.py`, `learner.py`)
- Backbone matches the tinyGPT baseline (byte vocab, d=256, 4 pre-LN blocks, 4 heads, tied
  embeddings, AdamW lr 2e-3, cosine schedule). Block `l` has `3^(l+1)` copies of all its
  linear weights (qkv, proj, fc1, fc2): 3 + 9 + 27 + 81 = 120 copies, 94.8M parameters stored,
  3.26M active per token (same as the baseline).
- **Routing is per token and causal.** Token at node `n` of depth `l` is routed by node `n`'s
  selector (`Linear(d, 3)` on its LayerNormed hidden state) to child `3n + k`. Hard choice
  (Gumbel-max sample during training, argmax at eval); the selector learns through a
  straight-through gate `p_k / stop_grad(p_k)` scaling the block's residual output.
  Small switch-style load-balance loss (coef 0.01) per node.
- All copies at a depth start **identical**. After every optimizer step:
  `W_c <- W_c + lam * (mean_group - W_c)`.
  `group="depth"` (default, my reading of "same layer"): mean over all copies at that depth.
  `group="siblings"`: mean over the 3 children of the same parent.
  `lam=0` = copies drift freely; `lam=1` = re-tied every step (routing still happens but all
  branches are the same function, so it's ≈ the baseline).
- Logs every 100 steps: copies used per depth, selector entropy, and `spread` (relative
  distance of copies from their depth mean).

## Run
```bash
cd experiments/new_architecture
python -m sample_efficiency --learner fractal.learner:make_learner \
  --learner-kwargs '{"lam": 0.1, "group": "depth"}' --seeds 0 \
  --compare sample_efficiency/results/tinyshakespeare_2M/gpt.json --out fractal/results/lam0.1_2M.json
```
~4.5 s/step single-threaded on CPU (≈75 min for 2M tokens), mostly AdamW + averaging over the
95M stored parameters.

## Results
See `results/README.md`.
