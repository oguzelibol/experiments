# Hybrid evolution + backprop language model (v0 draft)

**Status: first guess at the design, pending Oguz's description of the hybrid he has in mind.**

## Idea
Evolution searches over the *architecture and training hyperparameters*; backprop trains the
*weights*. Weights are never thrown away: a child inherits its parent's weights (and Adam moments)
wherever parameter names and shapes match (Lamarckian inheritance).

- `genome.py`: a genome is `d_model`, a list of residual blocks (`attn` / `mlp` / `conv`, each
  with a stable id), and `lr`, `weight_decay`, `dropout`. Mutations: change lr/wd/dropout,
  add/remove/swap/change a block, widen `d_model`.
- `model.py`: builds a byte-level causal LM from a genome. Every block's output projection is
  zero-initialised, so inserting a block leaves the network's function unchanged; blocks are
  named by id, so insertions/removals/swaps keep the other blocks' weights. Widening copies the
  overlapping slice (approximately function preserving).
- `learner.py`: `HybridEvoLearner`. Per `train_step(x, y)`:
  1. every member is scored on the batch *before* training on it (prequential loss, a free held-out
     signal that directly measures learning from the stream),
  2. every member takes a backprop step on the same batch (so data is counted once),
  3. every `gen_steps` steps the worst members are replaced by mutated children of the elites.
  `eval_loss` uses the best member (or a top-k ensemble with `ensemble_k`).
- `baseline.py`: plain backprop on the default genome, same interface.

## Evaluator interface
Matches the sibling `sample_efficiency/` evaluator: `train_step(x, y) -> dict`,
`eval_loss(x, y) -> float` (nats/token, no learning), `num_params()`. Stats include
`forward_tokens` (approx. fwd+bwd token passes) so compute can be reported next to data.

## Smoke test
```
cd experiments/new_architecture
python -m hybrid_evo.smoke_test --data tinyshakespeare.txt --steps 600 --gen_steps 50 --pop 6
```
CPU, B=16, T=128, 1.23M training tokens, validation on held-out 10%:

| tokens seen | backprop val | hybrid val |
|---|---|---|
| 205k | 2.551 | 2.531 |
| 410k | 2.460 | 2.216 |
| 819k | 2.242 | 1.910 |
| 1.23M | 2.092 | 1.840 |

Caveats: the hybrid used ~6x the compute (population of 6) and ended with a larger model
(432k vs 182k params), so this shows the machinery works, not that it is more sample
efficient than a well-tuned single model. A fair test needs the baseline tuned (size, lr) on
the same budget, multiple seeds, and the shared evaluator.

## Open questions / next steps
- Which hybrid Oguz has in mind (architecture search vs. PBT vs. evolving the learning rule).
- Crossover between members (blocks with shared ids make this natural).
- Fitness that rewards learning *speed* (slope of prequential loss) rather than level.
