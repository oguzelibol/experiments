# History and decisions

What was decided in this project, when, by whom and why, newest last. Results and their
evidence are in `THEORY.md`; predictions written before each round are in `HYPOTHESES.md` and
`PREDICTIONS.md`. This file is the index that ties them together, so a newcomer can follow how
the idea developed without reading every round.

Who: **Oguz** decided; **Claude** proposed or decided within what Oguz asked, open to override.

## 2026-11-26

- Repository created for experiments.

## 2026-12-05: the circles idea and the phase plan

- **The idea (Oguz).** Everyone talks to one shared autoregressive model conditioned on a
  per-person embedding (layerwise multiplicative gains, initialised to all ones). People are
  matched with their nearest embedding plus some random cross-circle matches. Conversation
  length pulls embeddings together (long) or pushes them apart (short); the network is trained
  toward the moved embedding ("new minus old" is the loss), maybe every x matches. Circles are
  clusters of similar embeddings; weights are averaged inside a circle, and one leader per
  circle averages hierarchically across circles. Offline people's embeddings talk to each
  other, judged by how well the AI continues the person's real chats.
- **Phases (Oguz and Claude).** 1 simulated text prototype in this folder; 2 measure; 3 real
  text chats on a small pretrained model; 4 voice, then video. Oguz said "go ahead and build"
  rather than wait for plan edits.
- **Push/pull is a spring (Oguz).** Too close pushes, too far pulls. Push and pull strengths
  and the "x seconds is a good exchange" threshold are hyperparameters (`good_seconds`,
  `k_push`, `k_pull`, `d_near`, `d_far`).
- **Self loss (Oguz).** Each person's embedding must also regenerate their own speech.
- **Voice (Oguz, 10:02 UTC).** No separate speech-to-text and text-to-speech: an end-to-end,
  full-duplex speech-to-speech model. Candidates found by Claude: Kyutai Moshi (7B, LoRA via
  moshi-finetune), NVIDIA PersonaPlex (Moshi plus a voice prompt and a role prompt), NVIDIA
  NemotronLabs VoiceChat (11B, no voice conditioning). Proposed: Moshi or PersonaPlex, where a
  stereo conversation trains both people's models by swapping channels.
- **Phase 1 built (PR 1, merged).** Circles recover hidden groups and averaging forces identity
  into the embedding, but a gains-only embedding carries the group, not the individual.
- **Objective for the experiments (Oguz).** Maximise the probability of finding the right
  person from their embedding (right person from K unseen utterances, `id1_post`, `id4_post`).
- **How experiments run (Oguz).** Hypotheses written down first and tested one by one, then
  results proven on progressively larger populations. Long runs go to the cloud. Claude merges
  its own PRs.
- **Round 1-2 (PR 3).** Accuracy depends only on separability d'. Tuned multipliers reach 0.58 /
  0.96 from 1 / 4 utterances among 48 people and hold up to 768 people. The spring settings
  form circles but barely move identification.
- **Live logging and a dashboard (PR 2, PR 8, PR 10).** Every run writes its metrics as it
  trains; the dashboard compares runs.
- **Round 3 (Oguz's ideas; PR 6).** Population-wide averaging instead of circle averaging, and
  a LoRA adapter as the embedding. **Decision: the person embedding is the personal half of a
  LoRA adapter on one shared network** (rank 4 best; rank 1 already beats 720 multipliers;
  rank 16 is worse). Population-wide averaging ties circle averaging. 0.66 / 0.98 among 48
  people, 0.64 / 0.97 among 768; the ceiling from stored data is about 0.71.
- **Round 4 (Oguz: do circles matter? PR 7).** A three-level adapter (personal, circle,
  population) neither helps nor hurts. **Decision: circles are optional.** All remaining
  errors are confusions inside a circle, where a circle-shared part cancels out.
- **Round 5 (Oguz: scale over population, circles, utterances; PR 9, PR 11).** Circle size sets
  accuracy, population size does not. Every cell was predicted beforehand to within 0.032.
  Listening until the best candidate leads by a fixed margin reaches 99% after 2.4 to 3.8
  utterances. Still open: newcomers with very little speech; groups too different for one
  network; a dip for circles of 48 at 768 people.
- **Side experiments (PR 4, PR 5).** A hybrid evolution plus backprop language model, and a
  sample-efficiency evaluator. Not part of the circles line.

## 2026-12-06: from experiments to a product

- **Direction (Oguz).** Build a real conversation platform: people are matched with the best
  person or AI to talk to. Matching uses a long-term person model (the adapter, as decided in
  round 3) and a short-term intent embedding. Satisfaction is the goal; conversation length is
  the first signal but not the only one. AI characters bootstrap the network. Every interaction
  is logged (with consent) and becomes training data. Whether circles help no longer matters
  on its own; matching quality does.
- **Staging (Oguz).** Text is the main track; audio first, then image and video, run in
  parallel. The audio prototype has moved to a private repository; `audio/SOTA.md` keeps the model survey.
- **Where the code lives (Oguz).** The platform gets its own private repository with a very
  modular codebase; this repository keeps the research and this history. The platform's own
  roadmap and decision log live there (`docs/ROADMAP.md`, `docs/DECISIONS.md`).
- **What carries over from this folder to the platform (Claude).** The LoRA-adapter person
  embedding with one shared network; population-wide averaging rather than circles; the
  identification test as one evaluation of person models on real data; random exploration
  matches (logged with their probability so policies can be compared from the logs); the
  spring push/pull as a candidate auxiliary loss for the matching representation.
