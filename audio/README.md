# Audio track: full-duplex voice conversations with per-person models

This folder is the **parallel modality track** of the platform. The main track ships the
text-only product and grows users. This track gets the same product working with
**voice first**, then image and video, without changing the rest of the system.

The platform goal (Oguz, 2026-12-06): people open the site, start talking with audio (later
video) on, and the best match for who they want to talk to (a person or an AI character)
appears. Every person has

* a **long-term embedding**: a per-person LoRA adapter on a shared speech model, trained on
  everything they have said so far, so that given the adapter the next utterance can be
  predicted, and
* a **short-term intent embedding**: what they want right now, from the last minutes.

Matching uses both. All interactions are logged so the models keep training on real data.

Files here:

| File | What it holds |
|---|---|
| [PLAN.md](PLAN.md) | Stages A0 to A6, what each delivers and its exit test |
| [DECISIONS.md](DECISIONS.md) | Decision log, newest last, with the reason for each |
| [SOTA.md](SOTA.md) | State of the art for open full-duplex speech models, checked 2026-12-06 |
| [COMPUTE.md](COMPUTE.md) | GPU needs and cost estimates per stage |
| `convo_audio/` | The prototype package (interfaces, logging, adapters, intent, signals) |
| `tests/` | `python -m pytest audio/tests` runs on CPU with numpy only |
| `_vendor/circles/` | copy of the platform's shared contracts draft (Session, Event, PersonEmbedding, IntentVector, SatisfactionSignal, JSONL logger); deleted when this moves to the platform repo |

## How the package plugs into the platform

```
           +-------------------- platform (text track owns this) --------------------+
           |  Matcher(long-term adapter vector, short-term intent)  ->  pair / AI char |
           +------------------------------------+--------------------------------------+
                                                | ModalitySession API (same for text, audio, video)
   +--------------------------------------------v--------------------------------------+
   | convo_audio                                                                      |
   |  SpeechBackend  (mock | moshi/personaplex | later: haru, ...)  full-duplex frames  |
   |  AdapterRegistry  per-person LoRA, versioned          -> long-term embedding      |
   |  IntentTracker    EMA of recent utterance embeddings  -> short-term embedding     |
   |  recorder         shared JSONL log; audio as blob:// wav chunks + utterances       |
   |  signals          duration, balance, overlap, backchannels, ratings, rematch      |
   |  dataset          logs -> moshi-finetune manifests, both channels, per person     |
   +----------------------------------------------------------------------------------+
```

Each box is one module with one interface, so a backend, an encoder or the log store can be
swapped without touching the others. The code moves to the new private platform repo once it
exists; this folder keeps the history and decisions.

## Running

```
pip install numpy pytest
python -m pytest audio/tests -q
python -m audio.convo_audio.demo      # mock two-party call: logs, signals, intent, export
```

The real backend needs a GPU and `pip install moshi` (see COMPUTE.md).
