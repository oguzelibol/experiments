# Circles: a shared model that learns each person

Phase 1 prototype: text only, with simulated people standing in for real ones.

## The idea

Everyone talks to the same autoregressive model, conditioned on a per-person embedding.
The embedding is a set of layerwise multiplicative gains that start at all ones, so every
person begins with an identical, neutral model. People are matched with their nearest
embedding, they talk, and the length of the conversation moves their embeddings together
or apart. The network is then trained toward the moved embedding. People with similar
embeddings form circles, circles average their network weights, and one leader per circle
averages with the leaders of other circles.

## What is in here

| File | What it does |
| --- | --- |
| `personas.py` | Simulated people. Each has a hidden speaking style (a bigram distribution) and belongs to a hidden group. Similar people keep talking longer. The learner never sees any of this. |
| `model.py` | `CircleLM`: a small GRU language model whose layers are multiplied by the person's gains. |
| `network.py` | The loop: matching, conversations, the push/pull loss, local training, circle formation, hierarchical weight averaging. All hyperparameters live in `Config`. |
| `evaluate.py` | Metrics (below). |
| `run.py` | Entry point. `python run.py --variant full --set good_seconds=20 k_push=2`. Writes `runs/<name>.json` after every evaluation, so a run can be watched while it trains. |
| `runs/` | One JSON per run: config, status, and per-round metrics, training losses, conversation-length histogram and a 2-D embedding/circle snapshot. |
| `dashboard/` | `export.py` flattens `runs/*.json` into the four tables the experiment dashboard reads; `index.html` is the dashboard page. |

## The push/pull loss

A spring between two people's embeddings. How long they talked sets the distance they
*should* be at, and the loss pushes if they are closer than that and pulls if they are further:

    goodness = sigmoid((seconds - good_seconds) / sharpness_seconds)
    d_target = d_far - (d_far - d_near) * goodness
    loss     = k_pull * relu(d - d_target)^2 + k_push * relu(d_target - d)^2

| Hyperparameter | Meaning | Default |
| --- | --- | --- |
| `good_seconds` | An exchange longer than this is good, shorter is bad | 40 |
| `sharpness_seconds` | How gradual the bad-to-good transition is | 12 |
| `d_near`, `d_far` | Where a pair should sit after a very good / very bad exchange | 0.05, 0.30 |
| `k_pull`, `k_push` | Strength of pull and of push | 1, 1 |
| `x_matches` | Train the network after this many conversations | 2 |
| `anchor` | Weight of the "new embedding minus old embedding" term | 5 |

One step on this loss gives each person a target embedding. Local training then minimises

    self loss (the person's own embedding must reproduce what they said) + anchor * ||e - e_target||^2

over both the network and the embedding, so the embedding shift is backpropagated into the network.

## Metrics

- `ident`: given a person's unseen text, is their own embedding the best fit out of all 48? (chance 2%)
- `circles`, `purity`: how many circles formed, and whether each holds one hidden group (there are 4).
- `d_in`, `d_out`: mean embedding distance within and across hidden groups.
- `nll_own`: how well the model predicts a person's unseen text (`nll_true` = 1.64 is the best possible).
- `ai_fidelity`: when a person's agent talks on its own, how often is the output most likely
  that exact person's (chance 2%); `ai_group_fidelity` is the same at group level (chance 25%).

## Results (48 people, 4 hidden groups, 300 rounds, one seed)

| Run | ident | circles | d_in / d_out | nll_own | AI fidelity person / group |
| --- | --- | --- | --- | --- | --- |
| Full system, spring loss | 0.92 | 4 | 0.18 / 0.36 | 2.11 | 0.11 / 0.91 |
| First-draft contrastive loss | 0.92 | 4 | 0.16 / 0.49 | 2.11 | 0.14 / 0.92 |
| No push/pull at all | 0.90 | 9 | 0.34 / 0.57 | 2.11 | 0.15 / 0.87 |
| No weight averaging | 0.27 | 1 | 0.18 / 0.28 | 1.96 | 0.77 / 1.00 |
| Spring, `good_seconds=20` | 0.85 | 4 | 0.15 / 0.33 | 2.12 | 0.10 / 0.91 |
| Spring, `good_seconds=70` | 0.92 | 7 | 0.23 / 0.38 | 2.12 | 0.15 / 0.90 |
| Spring, `k_push=3` | 0.94 | 5 | 0.22 / 0.38 | 2.11 | 0.12 / 0.90 |
| Spring, measured 6 rounds after averaging | 0.46 | 4 | 0.19 / 0.40 | 1.93 | 0.71 / 0.99 |

What this says so far:

1. **Circles work.** With push/pull and averaging, the system recovers exactly the 4 hidden
   groups from conversation lengths alone. Without push/pull it fragments into 9 circles.
2. **Averaging is what forces identity into the embedding.** With averaging, the embedding
   picks the right person 92% of the time. Without it, each person's identity hides in their
   private weights and the embedding is nearly meaningless (27%).
3. **The embedding is not yet expressive enough to be the whole person.** Right after
   averaging, an agent's own speech is clearly from the right group (91%) but only rarely
   pins down the exact individual (11%, chance is 2%). A few rounds later the private
   weights have re-absorbed the individual detail (71%) and the embedding matters less.
   Closing this gap is the main open problem.
4. **The threshold matters.** A low `good_seconds` calls most exchanges good and squeezes
   everyone together; a high one keeps people apart and fragments circles.

Caveats: one seed, tiny model, synthetic styles. Nearest-embedding matching only slightly
lengthened conversations (about 42 to 45 simulated seconds).

## Dashboard

The experiment dashboard shows, for any run and against any other: status and progress, the key
outputs (identity accuracy, circles vs hidden groups, purity, AI fidelity, own-text loss), every
metric over training rounds for all runs at once, the embedding map with circles and leaders at any
round, the conversation-length histogram against `good_seconds`, the full hyperparameter table, and
a comparison table of all ablations and sweeps.

    python run.py --name my_run --note "what changed" --set k_push=2 log_every=10
    python dashboard/export.py      # -> dashboard/data/{runs,curves,embeddings,conv_hist}.json

Then upload the four files to the dashboard (or ask Claude to). The runs in `runs/` reproduce the
results table above with `log_every=10`, plus a second seed of the baseline.

## Next

- Make the per-person part more expressive (for example low-rank per-layer adapters instead
  of gains only) and average only the shared part, then re-measure point 3.
- Real text chats on a small pretrained language model.
- Voice: an end-to-end, full-duplex speech-to-speech model rather than separate speech-to-text
  and text-to-speech. Candidate base: Kyutai Moshi (7B, open weights, LoRA fine-tuning via
  `moshi-finetune`), or NVIDIA PersonaPlex, which is Moshi plus a voice-prompt embedding and a
  text role prompt. These models take a two-channel conversation, one speaker per channel, so
  one recorded exchange between two people trains both agents: A's with A on the model channel,
  and B's with the channels swapped. The per-person part is the voice embedding plus a small
  adapter; circles average the adapters.
