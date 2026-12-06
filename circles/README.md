# Circles: a shared model that learns each person

Phase 1 prototype: text only, with simulated people standing in for real ones.

## The idea

Everyone talks to the same autoregressive model, conditioned on a per-person embedding.
The embedding is a set of layerwise multiplicative gains that start at all ones, or the
person's half of a low-rank (LoRA) adapter that starts at zero, so every person begins with an
identical, neutral model. People are matched with their nearest
embedding, they talk, and the length of the conversation moves their embeddings together
or apart. The network is then trained toward the moved embedding. People with similar
embeddings form circles, circles average their network weights, and one leader per circle
averages with the leaders of other circles.

## What is in here

| File | What it does |
| --- | --- |
| `personas.py` | Simulated people. Each has a hidden speaking style (a bigram distribution) and belongs to a hidden group. Similar people keep talking longer. The learner never sees any of this. |
| `model.py` | A small GRU language model conditioned on the person's embedding: multipliers on its layers (and optionally gates), or a LoRA adapter on every weight matrix whose per-person half is the embedding (`emb_sites="lora4"`). Everyone's copy is stored stacked so the whole population trains in one pass. |
| `network.py` | The loop: matching, conversations, the push/pull loss, local training, circle formation, hierarchical weight averaging. All hyperparameters live in `Config`. |
| `evaluate.py` | The identification test and the quantities the theory is built on. |
| `run.py` | One run. `python run.py --set good_seconds=20 k_push=2`. With `--name`, writes `runs/<name>.json` after every evaluation, with training signals and embedding snapshots, so a run can be watched while it trains. |
| `runs/` | The runs shown on the experiment dashboard: defaults, tuned, a second tuned seed and ablations, 300 rounds, evaluated every 10. |
| `dashboard/` | `export.py` turns `runs/*.json` and `results/*.jsonl` into the tables the experiment dashboard reads; `index.html` is the dashboard page. |
| `sweep.py`, `scale.py` | The experiments: one hyperparameter at a time, combinations, and growing the population. |
| `HYPOTHESES.md`, `PREDICTIONS.md` | What was predicted, written before the runs. |
| `grid.py`, `analyze_grid.py` | Population size x circle size x utterances heard, each cell predicted beforehand, and the listen-until-confident test. |
| `data_ceiling.py` | How well any learner could identify people from the speech it has stored. |
| `DECISIONS.md` | **History**: what was decided, when, by whom and why, with links to the rounds and PRs. |
| `THEORY.md` | **Start here for results**: the theory of what makes a person identifiable from their embedding, the evidence, and the tuned settings (`tuned.json` for multipliers, `tuned_adapter.json` for the adapter with one shared network). |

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

## Results

See `THEORY.md`. In short: with tuned settings the right person is found from 4 short utterances
96% of the time among 48 people (59% with the defaults, 99.7% is the best possible), and 94% of
the time among 768 people. The three things that matter are how often weights are
averaged, how many places in the network the embedding acts on, and keeping the embedding's
updates small. The push/pull settings decide whether circles form but barely affect identification.

The best setup so far (`python run.py --adapter`) uses a rank-4 LoRA adapter as the person
embedding and one identical network for everyone, averaged over the whole population every
round. It finds the right person from a single utterance 66% of the time among 48 people and
64% among 768 (58% and 55% with multipliers; 76% is the best possible), it tolerates averaging
ten times less often, its circles match the hidden groups exactly at every size, and its
agents' own speech matches their person more than half the time at every size.

Circles themselves do not help tell people apart in this simulation: a three-level adapter
(`circle_rank`: part personal, part shared by the circle, network shared by everyone) scores
the same as an all-personal one. See "Round 4" in `THEORY.md`.

How hard a person is to find depends on how many people share their circle and on how much is
heard, not on the size of the population ("Round 5"): about 0.75, 0.65, 0.55 and 0.44 from one
utterance in circles of 6, 12, 24 and 48, at every population from 96 to 768, and 99% or more
from eight. Listening until the best candidate leads by a fixed margin reaches 99% after 2.4
to 3.8 utterances on average.

The first version of this prototype (one network object per person, results in the history of
this folder) was replaced by a vectorised simulator that produces the same qualitative behaviour
and runs populations of several hundred people.

## Dashboard

The experiment dashboard shows any run against any other: progress, the key outputs (found from 1
and 4 utterances, circles against hidden groups, purity, AI speech matching the person and group),
every metric over training rounds for all runs, the embedding map with circles and leaders at any
round, conversation lengths against `good_seconds`, the full configuration, a table of all runs,
and every sweep in `results/` as a bar chart and table.

    python run.py --tuned --name my_run --note "what changed" --set k_push=2 log_every=10
    python dashboard/export.py      # -> dashboard/data/*.json

Then upload the files in `dashboard/data/` to the dashboard (or ask Claude to).

## Next

- Real text chats on a small pretrained language model, with a per-person LoRA adapter as the
  embedding (shared half in the network, personal half as the embedding).
- Voice: an end-to-end, full-duplex speech-to-speech model rather than separate speech-to-text
  and text-to-speech. Candidate base: Kyutai Moshi (7B, open weights, LoRA fine-tuning via
  `moshi-finetune`), or NVIDIA PersonaPlex, which is Moshi plus a voice-prompt embedding and a
  text role prompt. These models take a two-channel conversation, one speaker per channel, so
  one recorded exchange between two people trains both agents: A's with A on the model channel,
  and B's with the channels swapped.
