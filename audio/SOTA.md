# Open full-duplex speech-to-speech models (checked 2026-12-06)

The project decided on 2026-12-05 to use one end-to-end, full-duplex speech-to-speech model
rather than separate STT and TTS. This page re-checks what is available.

| Model | Size | Weights license | Fine-tune code | Voice / persona conditioning | GPU |
|---|---|---|---|---|---|
| Kyutai Moshi | ~7.7B | CC BY 4.0 | yes, `kyutai-labs/moshi-finetune`, LoRA (rank <= 128), adapters saved separately | none (2 preset voices) | 24 GB inference; LoRA ~40 GB on 1 H100 |
| NVIDIA PersonaPlex-7B-v1 (Jan 2026) | 7B, Moshi architecture | NVIDIA Open Model License (gated), code MIT | not in repo; Moshi-compatible so moshi-finetune should apply (to verify, step A1) | voice prompt embedding + text role prompt | tested on A100 80 GB, CPU offload option |
| Kyutai moshika-rl-seamless (Jun 2026) | 8B | CC BY-NC 4.0 (non-commercial) | - | - | Moshi-class |
| Haru-4B (higurashi, Nov 2026) | ~5B, Qwen3.5-4B backbone, continuous latents | Apache 2.0 | **not yet released** (listed as planned) | text character card + 3 s to 3 min reference voice clip | ~12 GB, runs on Mac via MLX |
| MiniCPM-o 4.5 (Feb 2026) | 9B | Apache 2.0 | - | reference clip; also sees video | 19 GB bf16, 11 GB int4 |
| Raon-SpeechChat-9B (Apr 2026) | 9.7B | CC BY-NC 4.0 | - | reference clip | 16 GB+ |
| Sophon-Realtime v1 (Nov 2026) | 32B + speech generator | Apache 2.0 | - | - | 80 GB |
| NemotronLabs VoiceChat (Aug/Sep 2026) | 11B | open | - | no voice conditioning | - |

Research worth borrowing (no weights or code stated):

* **CharDuplex** (GLM-4-Voice based): character-consistent full-duplex via character-conditioned
  SFT plus RL in a simulated full-duplex gym (GRPO; rewards for character adherence, response and
  yielding delay). Beats PersonaPlex on SpeechRole-Eval (0.785 vs 0.651). This is the recipe for
  our multi-character AI agents.
* **"An LLM is all you need"** (Nov 2026): frozen Qwen3-Omni thinker + ~97M trained params (LoRA,
  audio adapter) + a PersonaPlex-initialised talker; ~30 GPU-hours on one B200. Shows a small
  adapter on a frozen backbone is enough to learn full-duplex timing, which supports per-person
  adapters being cheap.
* **Kyutai RL for interactivity** (Jun 2026): GRPO with per-axis rewards (pauses, turn-taking,
  backchannels, interruptions). Same reward axes are our satisfaction signals (signals.py).

## Conclusion

* Primary stack: **PersonaPlex weights on the Moshi code path** for the AI characters (voice
  prompt + role prompt give multiple characters for free) and **moshi-finetune LoRA** for the
  per-person long-term adapter. Fallback if PersonaPlex does not take moshi-finetune LoRA: plain
  Moshi (CC BY 4.0).
* Watch: **Haru-4B**. Apache 2.0, half the GPU, voice from a reference clip. When its
  fine-tuning code ships, it may become the cheaper backend; the backend interface keeps that a
  one-file change.
* Non-commercial weights (moshika-rl-seamless, Raon) are fine for research but not for the
  public site.

Sources: [comparison, 2026-11-23](https://vdf.ai/blog/open-source-speech-to-speech-models/),
[moshi-finetune](https://github.com/kyutai-labs/moshi-finetune),
[PersonaPlex](https://github.com/NVIDIA/PersonaPlex),
[Haru-4B](https://explainx.ai/blog/haru-4b-open-full-duplex-speech-model-apache-qwen3-5-higurashi-2026),
[CharDuplex](https://arxiv.org/pdf/2609.34461), [LLM is all you need](https://arxiv.org/pdf/2611.14774v1),
[moshika-rl-seamless](https://huggingface.co/kyutai/moshika-rl-seamless).
