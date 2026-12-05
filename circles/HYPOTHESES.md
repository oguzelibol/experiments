# Hypotheses for maximising identification from embeddings

Written before the experiments were run (2026-12-05). Results are filled in afterwards in
`THEORY.md`; this file is not edited to match them.

**Goal.** Maximise the probability of finding the right person from the embeddings: take K
unseen utterances from a person, score them under every candidate embedding using the
circle-averaged network, and pick the best. Accuracy at K = 4 is the headline number (`id4_post`).

**Starting point** (48 people, 4 groups, 300 rounds, default settings): accuracy 0.32 / 0.61 / 0.85
at K = 1 / 4 / 12. The best any method could do from the same utterances, using the true hidden
styles, is 0.76 / 0.997 / 1.0. The model captures 17% of the true separability between two people
in the same group (`eff_in`).

## H1. Measurement law: accuracy depends only on separability

For a person p and an impostor q, the log-likelihood ratio of one utterance has mean mu and
standard deviation sigma. Let d' = mu / sigma. Then the chance that q beats p on K utterances is
Phi(-sqrt(K) d'), and overall accuracy follows from the d' of all impostors (their scores share
the true person's own score, so they are correlated with rho of about 0.5).

- Prediction 1a: the accuracy predicted from d' alone matches measured accuracy within 0.05 across
  every run and every K.
- Prediction 1b: every hyperparameter affects accuracy only through d'. Runs with very different
  settings but equal nearest-impostor d' have equal accuracy.

Consequence if true: tuning reduces to raising d' of the nearest impostors, which are circle-mates.

## H2. Capacity: the embedding is too small to hold a person

Two people in a group differ along about vocab x (vocab - 2) = 960 directions (their bigram
tables). The embedding has 144 multipliers. 144 / 960 = 15%, close to the 17% measured.

- Prediction 2a: giving the embedding more multiplicative sites (gate gains: 432 then 720
  multipliers) raises `eff_in` substantially (at least 1.5x at 720) and accuracy with it.
- Prediction 2b: `eff_in` rises with the hidden size d and falls for d = 24.
- Prediction 2c: in a world with a smaller vocabulary (fewer style directions), the same
  144-multiplier embedding captures a larger share.

## H3. Timescales: identity goes to whichever learns faster

Between averaging steps, a person's private weights and their embedding both learn their style.
Averaging erases what the weights learned.

- Prediction 3a: accuracy rises with the embedding learning rate relative to the weight learning
  rate, up to the point where training becomes unstable.
- Prediction 3b: averaging more often raises accuracy with the averaged network; averaging rarely
  lowers it.

## H4. Spring calibration: pulling similar people together hurts telling them apart

The spring is what forms circles, but identification errors are almost all between circle-mates,
and the pull moves exactly those people toward each other.

- Prediction 4a: accuracy rises as `d_near` increases from 0 toward the natural nearest-neighbour
  distance (about 0.15) and is flat beyond it; circles survive as long as `d_near` < `d_far`.
- Prediction 4b: accuracy falls as `anchor` (how hard the embedding is held to its spring target)
  increases.
- Prediction 4c: a low `good_seconds` (most chats count as good, so mostly pulling) lowers
  accuracy; a high one fragments circles.
- Prediction 4d: with the spring off, accuracy is about the same or better, but circles are worse.

## H5. Data: more history helps only until capacity binds

- Prediction 5a: with the 144-multiplier embedding, doubling the history kept per person changes
  accuracy by less than 0.03. With a larger embedding it helps more.

## H6. Scale: more people costs little if circle size stays fixed

Adding people while keeping groups of 12 adds only far-away impostors.

- Prediction 6a: beating all impostors inside your group (`win_in`) stays constant as the
  population grows.
- Prediction 6b: accuracy at 2N is predicted from the run at N by
  acc(2N) = acc(N) x win_out(N) ^ ((2N - 12) / (N - 12) - 1). Each prediction is written to
  `results/scale_predictions.jsonl` before the larger run starts.
- Prediction 6c: circles still equal the hidden groups (purity above 0.95) at every size.
