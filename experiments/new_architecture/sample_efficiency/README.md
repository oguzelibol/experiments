# Sample-efficiency evaluator for language modeling

Measures how much a model learns per training token. It is model-agnostic:
anything with a `train_step` and an `eval_loss` can be evaluated, whether it
learns by backprop, evolution, counting, or a mix.

Run commands from `experiments/new_architecture/`.

## Interface

```python
class MyLearner:
    def train_step(self, x, y) -> dict | None:
        # x, y: LongTensor [B, T], bytes 0..255, y = x shifted by one.
        # Learn from this batch however you like. Reusing the batch several
        # times inside one call is allowed: data is what's being counted.
        return {"loss": ..., "forward_tokens": ...}   # optional stats

    def eval_loss(self, x, y) -> float:
        # mean next-token cross-entropy in nats; must not learn
        ...

    def num_params(self) -> int:   # optional
        ...

def make_learner(ctx):             # ctx: RunContext(seed, vocab_size, seq_len,
    return MyLearner(...)          #   batch_size, budget_tokens, device)
```

Any `nn.Module` mapping `[B, T] -> logits [B, T, 256]` can be wrapped with
`BackpropLearner(model, optimizer, scheduler)`.

```python
from sample_efficiency import evaluate, compare, format_report, make_baseline
base = evaluate(make_baseline, name="tinygpt", budget_tokens=2_000_000, seeds=[0, 1, 2])
mine = evaluate(make_learner, name="mine", budget_tokens=2_000_000, seeds=[0, 1, 2])
print(format_report(mine, compare(mine, base)))
```

CLI:

```bash
python -m sample_efficiency --learner baseline --out baseline.json
python -m sample_efficiency --learner hybrid_evo.learner:make_learner \
    --compare baseline.json --plot curves.png --out hybrid.json
```

## Protocol

* **Data**: byte-level (vocab 256, no tokenizer), so loss is reported in
  **bits per byte (bpb)**. Corpora: `tinyshakespeare` (default, ~1 MB),
  `enwik8` (standard 90M/5M split), `tinystories` (validation file), or
  any local file path. Downloads are cached in `~/.cache/sample_efficiency`
  (override with `SE_DATA_DIR`).
* **Training stream**: the train split is cut into non-overlapping windows
  visited in a seeded random order, so every token the learner sees is new
  until the corpus runs out. `--unique-limit N` caps the unique data at N
  tokens and repeats it (the data-constrained, multi-epoch regime).
* **Evaluation**: a fixed set of validation windows, identical for every
  model and seed, evaluated at step 0 and ~16 log-spaced points up to the
  budget.
* **Seeds**: each seed builds a fresh learner and a differently ordered
  stream; results report mean ± std.

## Metrics

| metric | meaning |
|---|---|
| learning curve | val bpb vs training tokens seen (log x-axis) |
| tokens to target | tokens needed to first reach each target bpb (log-interpolated) |
| AULC | mean bpb over log-uniform token counts in the budget; weighs small-data and large-data regimes equally; lower is better |
| power-law fit | `bpb ≈ E + A·D^-α`; α is the data-scaling exponent |
| data multiplier (vs baseline) | baseline tokens ÷ model tokens to reach the same bpb, per target and geometric mean; >1 means more sample efficient |
| effective data multiplier at budget | tokens the baseline needs to match the model's final loss ÷ the model's budget (extrapolated by power law if the baseline never gets there, and flagged) |

Compute is reported alongside but not mixed in: wall time, `num_params`, and
`forward_tokens` if the learner returns it.

## Baselines

* `baseline` (`make_baseline`): byte-level GPT, 4 layers, d=256, 4 heads,
  ~3.3M params, AdamW lr 2e-3, cosine to the budget, one optimizer step
  per batch (`passes=k` replays each batch k times). **Untuned first guess.**
* `sample_efficiency.examples.bigram:make_bigram`: count-based bigram, no
  gradients. Cheap floor and an example of a non-backprop learner.

## Known caveats

* With a cosine schedule, intermediate points on the baseline curve are
  under-annealed compared with a run tuned to stop there. For strict
  "loss at budget D" comparisons, run separate budgets.
* Context length is fixed by the evaluator (`--seq-len`, default 128; batch 16);
  models are compared at the same context.
* Tiny Shakespeare is small (~1M train bytes) and overfits quickly;
  use enwik8 or TinyStories for budgets above ~1M tokens.

Tests: `python -m pytest -q sample_efficiency/tests`.
