First reference run on CPU (2026-12-05), Tiny Shakespeare, 2M training bytes,
batch 16 x 128. Baseline is untuned and only 1 seed; bigram has 3 seeds.

- tinygpt (3.3M params): final 2.68 bpb, reaches 3.0 bpb at ~0.98M tokens
- bigram counts: plateaus at ~3.60 bpb by ~0.1M tokens
