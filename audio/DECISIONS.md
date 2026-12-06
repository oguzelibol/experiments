# Audio track decision log

Newest last. Each entry: date, decision, who decided, why.

1. **2026-12-05, Oguz:** no separate STT and TTS. Use one end-to-end, non-cascaded, full-duplex
   speech-to-speech model. STT and TTS are the same model with direction switched.
2. **2026-12-05, Oguz:** use a strong pretrained speech model rather than a custom
   encoder/decoder. Candidates then: Kyutai Moshi, NVIDIA PersonaPlex, NemotronLabs VoiceChat.
3. **2026-12-05, circles simulation (circles/THEORY.md):** a low-rank adapter (W + B_p A, A
   shared, B_p per person) carries identity better than per-layer gains; rank 4 was best in
   simulation. This is the design for the per-person speech adapter (H-A3 tests it on speech).
4. **2026-12-06, Oguz:** the per-person LoRA adapter is the long-term embedding (everything the
   person has said and done); a short-term intent embedding is added; matching uses both. Audio
   is a parallel track to the text product; image and video come after audio. Log all
   interactions for retraining. Keep everything modular.
5. **2026-12-06, Claude (audio thread):** after re-checking open models (SOTA.md), primary
   stack is PersonaPlex weights on the Moshi code path for AI characters, with moshi-finetune
   LoRA for per-person adapters; plain Moshi (CC BY 4.0) is the fallback. Haru-4B (Apache 2.0,
   ~12 GB) is the one to watch once its fine-tuning code ships. Non-commercial weights are
   excluded from the public product. Reason: only the Moshi family has released LoRA training
   code today, and PersonaPlex adds voice and role prompts for multiple characters.
6. **2026-12-06, Claude:** log format = stereo wav (one channel per participant) + events.jsonl
   + consent flags (`Session.consent`). Reason: it exports directly to moshi-finetune's format and
   one conversation trains both participants (channel swap).
7. **2026-12-06, Claude:** short-term intent = exponentially decayed mean of recent utterance
   embeddings, encoder pluggable (text encoder on the model's own transcript first). Reason:
   cheap, works for text and audio alike, so the matcher sees one space.
8. **2026-12-06, Claude:** satisfaction is a vector of signals (duration, turn balance,
   overlap, backchannels, latency, explicit rating, rematch, early leave), not just length,
   following Oguz's note that the longest conversation is not always the best.
