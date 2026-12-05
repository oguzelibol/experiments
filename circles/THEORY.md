# How to maximise the chance of finding the right person from the embeddings

This is the theory, the evidence for it, and the tuned settings it leads to. The hypotheses
were written before the experiments (`HYPOTHESES.md`), and the predictions for the combined
setting and for each larger population were written before those runs (`PREDICTIONS.md`,
`results/scale_predictions.jsonl`).

## Result in brief

| | Default settings | Tuned settings | Best possible |
| --- | --- | --- | --- |
| Right person from 1 utterance | 0.28 | 0.58 | 0.76 |
| Right person from 4 utterances | 0.59 | 0.96 | 0.997 |
| Right person from 12 utterances | 0.83 | 1.00 | 1.00 |

48 people in 4 hidden groups, mean of 2 seeds. "Best possible" scores the same utterances with
the true hidden styles, which no learner can beat. The tuned result holds as the
population grows to 768 people in 64 groups: 0.94 to 0.96 on 4 utterances at every size, against
0.54 to 0.60 for the defaults.

![What each lever does](figures/levers.png)

## The test

Take K unseen utterances from a person. Score them under every candidate embedding, using the
network as it stands right after an averaging step, so that everyone in a circle shares the same
weights and only the embedding tells them apart. The person is found if their own embedding
scores best. An utterance is 6 to 15 tokens.

## The theory

**1. Accuracy is a function of separability and nothing else.** For a person p and an impostor
q, the log-likelihood ratio of one utterance has mean mu and standard deviation sigma. Call
d' = mu / sigma the separability of q from p. With K utterances the impostor is rejected with
probability Phi(sqrt(K) d'), and because every impostor is compared against the same person's
score, impostor scores are correlated with rho close to 0.5:

    P(right person) = E_z [ product over impostors q of Phi( (sqrt(K) d'_q + sqrt(rho) z) / sqrt(1 - rho) ) ]

Every hyperparameter acts on accuracy only through d'. Since d' enters with sqrt(K), raising d'
by a factor of 2 is worth exactly as much as hearing 4 times more speech.

**2. There is a fixed budget, and identity has to be forced into the embedding.** The true
styles give a ceiling on d' (1.25 for the nearest impostor here). The model's d' falls short of
it because a person's identity can be stored in two places: their embedding and their private
copy of the weights. Whatever the private weights learn about the person is erased at the next
averaging step, and it is invisible to a reader who only has the embedding. So the question for
every setting is: does it push identity into the embedding, or let it sit somewhere else?

**3. Three leaks account for the shortfall.**

- *Capacity.* The embedding can only hold as much of a person as it has independent
  multipliers acting at useful places in the network. More multiplicative sites raise the
  ceiling, with diminishing returns.
- *Drift.* Between two averaging steps the private weights move by roughly
  (weight learning rate) x (rounds between averages). Identity learned there is wasted, and the
  embedding ends up fitted to weights that no longer exist after averaging. Keep this product small.
- *Noise.* The embedding is an estimate of where the person sits. Large embedding steps and a
  strong pull toward the spring target both jiggle it, which shrinks d' even when the average
  position is right. Too small a step and the embedding never spreads out, so circles fail to form.

**4. The spring forms circles; it does not identify people.** Push/pull settings decide whether
circles form and how many, but once the three leaks are closed they move identification by
less than 2 points. They should be tuned for circle quality, not for identification.

## Evidence

All runs: 48 people, 4 groups, 200 rounds, 2 seeds per setting, 172 runs in total. Accuracy
below is for 4 utterances. Seed-to-seed spread is about 0.01 to 0.02.

| Hypothesis (written beforehand) | Outcome | Verdict |
| --- | --- | --- |
| H1. Accuracy predicted from d' alone matches measured accuracy within 0.05 | Correlation 0.997 / 0.995 / 0.982 at K = 1 / 4 / 12 over 172 runs. Mean error 0.008 / 0.034 / 0.043. The prediction is unbiased at K = 1 and 3 to 4 points too low at larger K | Held, with a small conservative bias |
| H2. A bigger embedding captures more of a person | 72, 144, 432, 720 multipliers give 0.43, 0.59, 0.71, 0.78. A smaller vocabulary (fewer style directions) gives 0.80. The gain is real but less than proportional to size | Held; proportionality did not |
| H3a. A faster embedding (relative to the weights) is better | The opposite. Embedding learning rate 0.3, 0.1, 0.03, 0.01 gives 0.28, 0.39, 0.59, 0.68 | Wrong. Replaced by the noise leak |
| H3b. Averaging more often is better | Averaging every 50, 25, 10, 5, 2 rounds gives 0.30, 0.44, 0.59, 0.75, 0.82 | Held; the largest single lever |
| H4a. Accuracy rises with `d_near` up to the natural distance | Flat: 0.59 to 0.62 across 0 to 0.25 | Not supported |
| H4b. A stronger hold on the spring target lowers accuracy | `anchor` 0, 1, 5, 20, 80 gives 0.65, 0.66, 0.59, 0.56, 0.54 | Held |
| H4c. Low `good_seconds` hurts; high fragments circles | 15 s gives 0.52; 70 s and 120 s give 12 and 48 circles in place of 4 | Held |
| H4d. Without the spring, accuracy is similar but circles are worse | 0.62 with 13 circles (default: 0.59 with 4) | Held |
| H5. More history matters little at 144 multipliers, more at 720 | 300 to 600 utterances: +0.06 at 144. 75 to 300: +0.16 at 720, then flat | Partly: data matters more than predicted |

Three further results came out of the second round, which was designed after H3a failed:

- **Drift is a useful variable.** With a slow embedding, accuracy stays between 0.80 and 0.86
  while (weight learning rate x rounds between averages) is at or below about 0.005, and
  mostly falls beyond it: 0.75 at 0.01, 0.80 at 0.015, 0.68 at 0.03. See `figures/drift.png`. The
  three learning rates do not collapse onto one curve exactly, so treat 0.005 as a rule of thumb.
- **Without sharing across circles, identity never reaches the embedding.** With cross-circle
  averaging switched off, the model itself is among the best of any run and an agent's own speech
  matches its person 59% of the time, yet the embedding finds the right person only 32% of the
  time and circles do not form. The identity is all in private weights. This is the clearest
  single demonstration of statement 2.
- **Circle-specific weights are not needed for identification at this scale.** Mixing everyone
  fully into one network gives the same accuracy as keeping circle-level differences (0.85 against 0.83).

![Separability predicts accuracy](figures/law.png)

### Do the levers add up?

Before combining them I wrote down two models (`PREDICTIONS.md`): gains multiply (predicting
0.96 for bigger embedding + slow embedding + averaging every round, and 0.99 with the rest) or
gains add (0.93 and 0.95). Measured: 0.94 and 0.96. Accuracy landed between the two and close to
additive, and d' came in slightly under the additive figure (0.86 and 0.91 against 0.90 and 1.01).
So the levers are close to independent but with diminishing returns as the ceiling approaches,
which is why they can be tuned one at a time.

Fourteen one-at-a-time changes around the tuned setting (learning rates, anchor, every spring
setting, matching exploration, mixing) all landed between 0.92 and 0.96. Nothing beat the tuned
setting by more than seed noise, so it sits on a flat optimum.

## Tuning recipe

In order of how much each step is worth:

1. **Average as often as you can afford, and keep drift under 0.005.** Set the averaging interval
   first, then choose the weight learning rate so that their product stays under the limit.
2. **Give the embedding as many multiplicative sites as the model has.** Gate gains as well as
   layer gains. If circles then fragment (as they did at hidden size 96), the spring distances
   need rescaling to the new embedding.
3. **Use a small embedding step, about 3 times the weight learning rate.** Lower than that and
   embeddings do not spread enough for circles to form; higher and noise takes over.
4. **Hold the embedding only loosely to its spring target** (`anchor` near 1), and keep a long
   history per person.
5. **Tune the spring for circles, last.** Put `good_seconds` between the typical within-group and
   across-group durations; in this world those are about 49 and 7 seconds and anything from 25
   to 60 works. Check circle count and purity, not identification.

### Tuned settings

| Setting | Default | Tuned |
| --- | --- | --- |
| `emb_sites` | `layers` (144 multipliers) | `layers+gi+gh` (720 multipliers) |
| `avg_every` | 10 | 1 |
| `emb_lr` | 0.03 | 0.01 |
| `lr` | 0.003 | 0.003 |
| `anchor` | 5 | 1 |
| `history_cap` | 300 | 600 |
| Spring (`good_seconds`, `d_near`, `d_far`, `k_pull`, `k_push`) | 40, 0.05, 0.30, 1, 1 | unchanged |

The tuned values are in `tuned.json`. The defaults in `network.py` are left as they were so that
earlier results stay reproducible.

## Scaling up

The population was doubled four times, from 48 to 768 people, keeping groups of 12 (so 4 to 64
hidden groups). Before each size was run, its accuracy was predicted from the run at half the
size: a person must still beat the impostors in their own group (unchanged), and must beat
proportionally more outsiders.

| People | Groups | Tuned, 4 utterances | Predicted | Default, 4 utterances | Predicted | Circles found (tuned) |
| --- | --- | --- | --- | --- | --- | --- |
| 48 | 4 | 0.96 | | 0.59 | | 4 to 5 |
| 96 | 8 | 0.94 | 0.96 | 0.55 | 0.57 | 8 |
| 192 | 16 | 0.96 | 0.94 | 0.60 | 0.54 | 16 |
| 384 | 32 | 0.95 | 0.96 | 0.56 | 0.57 | 32 |
| 768 | 64 | 0.94 | 0.95 | 0.54 | 0.51 | 64 to 66 |

Mean of 2 seeds; identification is tested on 48 randomly chosen people against all candidates.

![Accuracy as the population grows](figures/scale.png)

- **H6a held.** Beating everyone in your own group stays constant with size (tuned: 0.94 to 0.96),
  and so does the nearest-impostor d' (0.89 to 0.93). Identification is a within-circle problem.
- **H6b held for the tuned system and for 4 or 12 utterances.** Every tuned prediction was within
  0.02 of the measurement, and the default-settings predictions within 0.07. It failed for the
  default settings at 1 utterance, where the formula predicted 0.08 at 768 people and the
  measurement was 0.16: losses to outsiders are concentrated in the same weak people, not
  independent, so the formula is too pessimistic when outsiders matter.
- **H6c held.** Every circle contained people from a single hidden group at every size (purity
  1.00), and the number of circles matched the number of groups to within 2.
- **The tuned system never lost to an outsider** at any size on 4 utterances. The default system
  increasingly does (beating all outsiders falls from 0.98 at 48 people to 0.87 at 768).
- With 1 utterance the tuned system finds the right person 0.55 to 0.58 of the time at every
  size, against a ceiling of 0.76.

The two main levers were also re-tested on their own at 192 people. Averaging every round with a
slow embedding scored 0.85 (0.86 at 48 people), and the bigger embedding scored 0.71 (0.78 at 48
people), against 0.60 for the defaults and 0.96 for the tuned combination. Both still work at
four times the population, in the same order, with the embedding-size gain somewhat smaller.

One number does fall with size: how often an agent speaking on its own produces speech that is
most typical of its own person out of everyone (tuned: 0.31 at 48 people, 0.15 at 768). That
test is a single generated utterance judged against a growing number of candidates, so it gets
harder by construction, but it shows that generating in someone's style is further from solved
than recognising them.

## What this does not show

- Everything is simulated. The "people" are bigram styles, and conversation length is a clean
  function of style similarity. Real people will be noisier on both counts.
- The model is tiny. The capacity result says the embedding should act at many sites, but how
  that carries over to a large pretrained model is untested.
- Two seeds per setting. Differences under 0.03 should be read as ties.
- The ceiling is not reached: the tuned system uses about half of the identity information in
  each utterance ((0.91 / 1.25)^2), so it needs about twice the speech a perfect observer would.
- Circles did not improve identification here. Their value would have to come from something
  this test does not measure, such as privacy, communication cost, or better models for
  dissimilar groups.

## Reproduce

    pip install -r requirements.txt
    python run.py --tuned                                                          # one tuned run, about 1 minute
    python sweep.py baseline capacity timescale spring data drift combo refine   # about 1 hour on 4 cores
    python scale.py --sizes 48 96 192 384 768                                      # about 1 hour
    python sweep.py levers192
    python h1_check.py && python figures.py
