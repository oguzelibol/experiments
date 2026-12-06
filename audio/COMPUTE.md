# Compute and cost (estimates, 2026-12-06)

Prices are RunPod on-demand list prices read 2026-12-06: H100 PCIe $2.89/h, H100 SXM $4.39/h,
A100 80GB $2.09/h, L40S (48 GB) $1.09/h, L4 (24 GB) $0.69/h. Other providers are similar
within about 30%. Figures marked *est.* are my estimates and get replaced by measurements in A1.

| Need | GPU | Hours | Cost |
|---|---|---|---|
| A1 bring-up: serve PersonaPlex/Moshi (needs ~24 GB+), measure latency and streams per GPU | L40S or A100 80GB | ~40 | ~$45-85 |
| A1 check: one moshi-finetune LoRA run on PersonaPlex weights (~40 GB peak on 1 H100) | H100 | ~5 | ~$15-25 |
| A2 experiment: per-speaker adapters for ~50-100 speakers x 5 data sizes x 3 ranks, plus scoring | H100 | ~50-150 *est.* | ~$150-450 |
| Per-person adapter update in production (~30 min of their speech) | H100 | ~0.25-1 per update *est.* | ~$1-4 per person per update |
| Serving one live voice conversation | L40S/H100 shared via batching | streams per GPU unknown until A1 | *est.* $0.3-1 per conversation-hour |

Notes:

* moshi-finetune benchmark: 1x H100 ~12k tokens/s at 39.6 GB peak; LoRA rank <= 128 recommended;
  adapters can be saved separately, so storing one per person is cheap (tens of MB at rank 16).
* Serving many people with their own adapters needs multi-LoRA batching (one base model, many
  small adapters per batch). This is standard for text LLMs; for Moshi it has to be built or
  found in A1.
* The sandbox where this was written has no GPU. GPU runs need a cloud account (RunPod, Lambda,
  Modal or similar) with a spending cap.

**Proposed budget:** about $500 for the first month covers A1 and A2. Production serving cost
depends on user numbers and is estimated after A1.
