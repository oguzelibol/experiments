# Audio track plan (stages A0 to A6)

Each stage has one deliverable and an exit test. The text track sets the product; this track
must reuse its matcher, session API, character catalogue and log store, adding only what voice
needs. Status is kept up to date here.

| Stage | Deliverable | Exit test | Compute | Status |
|---|---|---|---|---|
| **A0** Interfaces | `convo_audio` package: backend interface, mock backend, interaction log format, intent tracker, satisfaction signals, export to moshi-finetune | tests pass on CPU; a mock call produces a log that exports to a valid moshi-finetune manifest | none | **done (this PR)** |
| **A1** Real backend | PersonaPlex (Moshi fallback) behind `SpeechBackend` on a rented GPU; browser call over WebSocket | two-way voice call with logs written; measured latency, concurrent streams per GPU, $ per conversation-hour; moshi-finetune runs on PersonaPlex weights | 1 GPU, ~40 h | next |
| **A2** Per-person speech LoRA (offline experiment) | per-speaker adapters on a public multi-speaker conversation corpus (Seamless Interaction) | hypotheses H-A1..H-A4 below tested and written up, like circles/ | ~1 H100, ~50-150 h | after A1 |
| **A3** Short-term intent from audio | intent vector from the model's own text stream (Moshi's inner monologue) + prosody, through the shared matcher | matcher consumes audio and text intents in one space; intent predicts the next topic better than chance | CPU/small GPU | after A2 |
| **A4** AI voice characters | the text track's characters get voices: PersonaPlex voice prompt + role prompt, one model serving all | users can talk to N characters; per-character satisfaction logged | serving | with A1 |
| **A5** Continual training | nightly job: logs -> per-person adapter updates and character model updates, with consent and deletion | adapter version N+1 predicts the person's held-out next week better than N | scheduled GPU | after A2 + real users |
| **A6** Image and video | video in (vision-capable duplex model, e.g. MiniCPM-o class), later avatar video out | separate plan when A5 runs | - | later |

## A2 hypotheses (to test one by one, as in circles/HYPOTHESES.md)

* **H-A1** A rank-r LoRA trained on a person's side of their conversations lowers next-frame
  loss on their held-out speech versus the base model. Measure minutes of speech needed for a
  given gain (curve over 1, 3, 10, 30, 100 minutes).
* **H-A2** The adapter identifies the person: from K unseen utterances, the right person's adapter
  gives the best likelihood (same metric as circles: id1, id4, d'). Circles found rank 4 best in
  simulation; test ranks 4, 16, 64.
* **H-A3** The circles finding carries over: a shared A with per-person B (adapter = flattened B)
  is as good as fully separate adapters and makes adapters comparable vectors for matching.
* **H-A4** Training on both channels of a stereo call (swap channels so each speaker is "the
  model" once) gives both participants useful adapters from one conversation.

## Transcripts without a live STT

The live loop has no separate STT or TTS (decision 1). Moshi-family models write their own text
stream, so the AI side's transcript is free. The human side gets its transcript offline, after
the call, with moshi-finetune's annotate.py (Whisper word timestamps), which the training export
needs anyway; the short-term intent can use the AI's text plus that transcript once it lands.
Whether a live human transcript is needed for intent during the first minute is a question for
A3.

## How the logs feed training

Every session goes into the platform's shared JSONL log (one file per session). Audio is not
inline: each channel is written to the blob store as wav chunks (`media_chunk` events, with
`channel` and `offset_s`) and each speech segment as an `utterance` event (`start_s`, `end_s`,
transcript when known). `dataset.export_moshi_finetune` rebuilds both channels and writes one
stereo training item per (session, participant) with that participant on the left channel,
which is what moshi-finetune trains the model to produce. Items are grouped per person so each
person's adapter trains on their own side.
Only participants with `Session.consent[person_id].training` are exported (AI agents always).

## Consent and safety (applies from A1)

Voice is biometric data. Before any real user audio is stored: explicit opt-in to recording
and training, per-person deletion that also removes their data from future adapters, no use of a
person's voice to speak to others unless they turn that on, and AI characters disclosed as AI.
The log format carries these flags so the exporter can enforce them.
