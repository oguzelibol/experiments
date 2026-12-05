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

**Update (round 3).** Using a LoRA adapter as the person embedding, with one identical network
for everyone, does better still: 0.66 on 1 utterance and 0.98 on 4 at 48 people, and 0.64 and
0.97 at 768. See "Round 3" below; the settings are in `tuned_adapter.json`. Sharing part of the
adapter inside each circle ("Round 4") neither helps nor hurts. Across populations of 96 to 768
and circles of 6 to 48 ("Round 5"), accuracy depends on the circle size and on how much is
heard, not on the population; listening until confident reaches 99% in 2.4 to 3.8 utterances.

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

## Round 3: an adapter as the embedding, and one network for everyone

Three questions from Oguz: does averaging over the whole population work as well as averaging
inside circles; what else could make the embedding more expressive; and would a LoRA adapter as
the embedding, with one identical network for everyone, be the best setup? Predictions P2 to P4
in `PREDICTIONS.md` were written before the runs.

**The setup.** With `emb_sites = "lora4"` every weight matrix W of the network becomes
W + B_p A. A is shared: it is part of the network, trained and averaged like every other weight.
B_p belongs to person p, starts at zero, and *is* the person's embedding: matching, the spring
and identification all use the flattened B_p (640 values per rank). An adapter is a product of
two matrices and the same adapter can be written with many different numbers, so two people's
adapters are only comparable because they share A. With `avg_scope = "population"` every
averaging step sets everyone's weights to the population mean, so there is one network.

### What it does at 48 people

| Embedding | Averaging | 1 utterance | 4 utterances | d' | AI speech matches its person |
| --- | --- | --- | --- | --- | --- |
| 720 multipliers (tuned) | circles | 0.58 | 0.96 | 0.91 | 0.31 |
| 720 multipliers | whole population | 0.59 | 0.97 | 0.94 | 0.34 |
| Adapter, rank 1 (640 values) | circles | 0.62 | 0.96 | 0.97 | 0.42 |
| Adapter, rank 2 | circles | 0.63 | 0.97 | 0.96 | 0.54 |
| Adapter, rank 4 | circles | 0.65 | 0.97 | 1.01 | 0.60 |
| Adapter, rank 8 | circles | 0.64 | 0.96 | 1.00 | 0.64 |
| Adapter, rank 16 (10,240 values) | circles | 0.61 | 0.96 | 0.96 | 0.72 |
| Adapter, rank 4 | whole population | 0.65 | 0.97 | 1.06 | 0.60 |
| Adapter, rank 4, strong spring (`anchor` 20) | whole population | 0.66 | 0.98 | 1.03 | 0.54 |
| Best possible from 600 utterances | | 0.71 | 0.99 | 1.15 | |
| Best possible (true styles) | | 0.76 | 0.998 | 1.26 | |

Mean of 2 seeds. Accuracy on 4 utterances is close to its ceiling for every row, so it no
longer separates the setups; 1 utterance and d' do.

![Adapter against multipliers](figures/adapter.png)

- **Population-wide averaging ties circle-level averaging**, for multipliers and for adapters.
  One shared network is also simpler. (At 768 people the multipliers do 2 points worse with it;
  see the scale-up below.)
- **An adapter beats multipliers at every rank.** Rank 1 has fewer values than the tuned
  multipliers (640 against 720) and still separates people better. What matters is what the
  embedding can express, not how many numbers it has: a multiplier rescales what the network
  already computes, an adapter adds new directions to it.
- **Rank barely matters, and too much rank hurts.** The share of the true difference between
  two people that the model captures rises with rank: 0.70, 0.85, 0.99, 1.10, 1.19 for ranks 1
  to 16 (the multipliers reach 0.58). Above 1 the model exaggerates differences it has seen in a
  person's history, which is the noise leak, and d' turns down. Rank 4 to 8 is the best trade.
- **Adding multipliers to an adapter does not help** (d' 0.97 at ranks 4 and 8, against 1.01
  and 1.00 for the adapter alone).
- **The adapter tolerates rare averaging.** Averaging every 10 rounds costs 1 point on 4
  utterances and 3 points on 1 utterance (d' unchanged at 1.02), where 144 multipliers with the
  same slow embedding fell from 0.86 to 0.68 on 4 utterances. Even with every default setting
  left untuned, a rank-4 adapter scores 0.95 on 4 utterances, where the default multipliers
  score 0.59. Averaging every 50 rounds does cost (0.82), and never
  averaging still fails (0.59): sharing weights remains necessary, just far less often.
- **Agents sound more like their person.** An agent's own generated utterance is most typical
  of its own person 0.60 of the time at rank 4 and 0.72 at rank 16, against 0.31 for multipliers.
- **Training longer does not help.** 400 rounds in place of 200 gives d' 1.04. The remaining
  gap is not an unfinished network.

### What limits identification now

"Best possible" has so far meant scoring with the true hidden styles. A learner never has
those; it has the speech it stored. `data_ceiling.py` fits each person's bigram table directly
from n utterances and runs the same test:

| Utterances stored per person | 1 utterance | 4 utterances | d' |
| --- | --- | --- | --- |
| 150 | 0.66 | 0.98 | 1.02 |
| 300 | 0.69 | 0.98 | 1.09 |
| 600 (what the system keeps) | 0.71 | 0.99 | 1.15 |
| 2,400 | 0.73 | 0.997 | 1.21 |
| True styles | 0.76 | 0.998 | 1.26 |

So about a third of the tuned multipliers' gap to the ceiling (0.91 against 1.26) was never
reachable with 600 utterances. The adapter closes roughly another third. What is left, 1.03 to
1.06 against 1.15, means the adapter uses its 600 utterances about as well as direct counting
uses 150.

### Circles from an adapter

With the clustering threshold used so far (0.6 of the median distance) adapter embeddings put
every person in a circle of their own. The group structure is still there: every person's
nearest embedding is in their own hidden group. But an adapter has many more values that carry
individual detail, so people in the same group sit at 0.77 of the distance between groups,
where the multipliers gave 0.59. Two changes restore clean circles at no cost in
identification: a threshold of 0.8, and a stronger hold on the spring target (`anchor` 20),
which brings the ratio back to 0.62. With multipliers a strong hold cost accuracy (H4b); with
an adapter it does not (d' 1.03 against 1.06). Under population-wide averaging circles no
longer decide who shares weights, so the threshold only affects what is reported.

### What changes in the theory

- *Capacity* is about what the embedding can express, not its size. Statement 3 said "as many
  multiplicative sites as possible"; an adapter of rank 1 beats all of them.
- *Drift* is a race between the embedding and the private weights for the same information. A
  multiplier embedding learns slowly and loses the race unless the weights are averaged every
  round. An adapter learns fast (d' 0.69 after 20 rounds, where the multipliers were at 0.38)
  and wins it even with averaging every 10 rounds. The 0.005 drift limit was a property of
  multipliers, not a constant.
- *Noise* now shows up as too much rank and as an embedding learning rate that is too high
  (0.03 gives d' 0.97, 0.01 gives 1.01, 0.003 gives 1.05).
- *Data* is a fourth limit: the speech stored per person caps d' at 1.15 here.
- Statement 4 stands, with one change: with an adapter the spring can be made strong without
  hurting identification, and it has to be, for circles to stay readable.

### Predictions and outcomes

| Prediction (P2 to P4, written beforehand) | Outcome | Verdict |
| --- | --- | --- |
| Population-wide averaging ties circles for multipliers: accuracy within 0.02, d' 0.90 to 0.97 | 0.97 against 0.96, d' 0.94 | Held |
| Adapter d' rises with rank through 8; rank 1 below the multipliers, rank 4 about 1.0, ranks 8 to 16 at 1.05 to 1.15; 16 flat or down | 0.97, 0.96, 1.01, 1.00, 0.96 for ranks 1 to 16 | Partly: rank 4 and the downturn at 16 held; rank 1 already beat the multipliers, and nothing reached 1.05 with circle averaging |
| Best rank scores >= 0.98 on 4 utterances and >= 0.65 on 1 | 0.97 to 0.98 and 0.65 to 0.66 | Borderline |
| Adapter plus multipliers within 0.03 in d' of the adapter alone | 0.04 lower at rank 4, 0.03 lower at rank 8 | Held at rank 8, just missed at rank 4; adding multipliers never helps |
| Adapter with population-wide averaging ties circles | 0.97 against 0.97 at rank 4, 0.97 against 0.96 at rank 8 | Held |
| A rank-4 adapter with default timing loses most of its gain (d' below 0.6) | d' 0.92 | Wrong. Led to the "race" reading of drift |
| Circles stay clean up to rank 4, fragment from rank 8 | Fragment from rank 2 (8 circles at rank 1) | Wrong on where; fixed by threshold and anchor |
| Averaging every 10 rounds keeps d' >= 0.9; every 50 stays above 0.7 | 1.02 and 0.68 | Held at 10, just missed at 50 |
| No averaging drops accuracy below 0.85 | 0.59 | Held |
| 400 rounds raise d' to >= 1.10 | 1.04 | Wrong |
| Embedding learning rates 0.003 and 0.03 are within 0.1 in d' of 0.01, neither better | 1.05 and 0.97 against 1.01 | Held on size; 0.003 is slightly better, within seed noise |
| Anchor 20 keeps d' within 0.05 and makes groups easier to read from distances | d' 1.03 against 1.06; 13 circles in place of 48 at threshold 0.6, 4 at 0.7 | Held |

### Scaling up

Two setups were grown from 48 to 768 people with the same protocol as before, each size
predicted from the one at half the size before it ran: the tuned multipliers with
population-wide averaging, and the adapter setup (`tuned_adapter.json`: rank 4, one shared
network, `anchor` 20, clustering threshold 0.8).

| People | Groups | Multipliers, circles: 1 / 4 utt. | Multipliers, one network: 1 / 4 utt. | Adapter, one network: 1 / 4 utt. | Adapter predicted | Adapter circles | AI speech matches its person: multipliers / adapter |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 48 | 4 | 0.58 / 0.96 | 0.59 / 0.97 | 0.66 / 0.98 | | 4 | 0.31 / 0.54 |
| 96 | 8 | 0.58 / 0.94 | 0.58 / 0.95 | 0.66 / 0.97 | 0.66 / 0.98 | 8 | 0.29 / 0.57 |
| 192 | 16 | 0.56 / 0.96 | 0.57 / 0.94 | 0.64 / 0.98 | 0.65 / 0.97 | 16 | 0.27 / 0.57 |
| 384 | 32 | 0.57 / 0.95 | 0.57 / 0.95 | 0.64 / 0.97 | 0.64 / 0.98 | 32 | 0.19 / 0.56 |
| 768 | 64 | 0.55 / 0.94 | 0.53 / 0.92 | 0.64 / 0.97 | 0.63 / 0.97 | 64 | 0.15 / 0.54 |

![The adapter at scale](figures/scale_adapter.png)

- **The adapter keeps its lead at every size**: 7 to 9 points on 1 utterance, 1 to 3 points on
  4 utterances, and d' between 1.02 and 1.08 against 0.89 to 0.93. From 48 to 768 people it
  loses 2 points on 1 utterance and 1 point on 4.
- **Every adapter prediction was within 0.013.** It never lost to an outsider on 4 utterances.
- **Circles from the adapter matched the hidden groups exactly at every size** (4, 8, 16, 32, 64
  circles, each holding people from a single group), and every person's nearest embedding was in
  their own group. I had expected clustering to start chaining groups together at 384 and 768;
  it did not.
- **Agents keep sounding like their person as the population grows.** With multipliers, how
  often an agent's own utterance is most typical of its own person fell from 0.31 to 0.15. With
  the adapter it stays between 0.54 and 0.57.
- **Population-wide averaging with multipliers tracks circle averaging up to 384 people** (within
  0.02 on 1 and 4 utterances, and within 2 circles of the group count). At 768 it is 2 points
  lower on 1 utterance, 1.5 on 4, and finds 77 circles for 64 groups. That is at the edge of what
  two seeds can resolve, but it is the one place where circle-level averaging may be doing
  something useful for multipliers.

| Prediction (P4) | Outcome | Verdict |
| --- | --- | --- |
| Multipliers with one network stay within 0.02 of circle averaging on 4 utterances, with circles equal to groups | Between 0.005 higher and 0.022 lower (0.015 lower at 768); circles within 2 of the groups to 384, 77 for 64 at 768 | Held on accuracy to within rounding, missed on circles at 768 |
| Adapter stays >= 0.05 above the tuned setup on 1 utterance and >= 0.08 on d', and loses <= 0.03 on 4 utterances from 48 to 768 | +0.07 to +0.09 and +0.10 to +0.16; loses 0.01 | Held |
| Nearest neighbour in the same group for >= 95% of people; clustering recovers groups to 192, uncertain beyond | 100% at every size; exact recovery at every size | Held, and better than expected at 384 and 768 |

## Round 4: do circles help tell people apart? A three-level adapter

Oguz's follow-up: if one network for everyone works best, do circles matter at all? His
hypothesis was that circles let us differentiate people better, and he proposed splitting the
adapter: one part personal, one part shared by the circle, and the rest of the network shared
by the population. Predictions P5 and P6 in `PREDICTIONS.md` were written before the runs.

**The setup.** `circle_rank = c` makes the last c rank components of everyone's adapter circle
property: at every averaging step they are replaced by the mean over the person's circle. The
other components stay personal, and the network (with the shared half of the adapter) is
population-wide. The embedding is still the whole adapter, so matching, the spring and circle
formation work as before. "p + c" means p personal and c circle components. Everything else is
`tuned_adapter.json`. 48 people, 6 seeds per setting.

| Adapter (personal + circle) | 1 utterance | 4 utterances | d' | Model loss | AI speech matches its person |
| --- | --- | --- | --- | --- | --- |
| 2 + 0 | 0.644 | 0.970 | 1.01 | 1.88 | 0.47 |
| 2 + 2 (the proposal at the size of the best setup) | 0.647 | 0.973 | 1.04 | 1.84 | 0.50 |
| 4 + 0 (best setup so far) | 0.663 | 0.977 | 1.07 | 1.83 | 0.59 |
| 4 + 2 | 0.652 | 0.979 | 1.05 | 1.82 | 0.59 |
| 4 + 4 | 0.654 | 0.978 | 1.07 | 1.81 | 0.58 |
| 8 + 0 | 0.651 | 0.977 | 1.05 | 1.82 | 0.66 |

Differences between settings, paired by seed (mean and standard error over 6 seeds):

| Comparison | d' | 1 utterance |
| --- | --- | --- |
| 4 + 4 against 4 + 0: add a circle part | +0.006 +- 0.010 | -0.009 +- 0.003 |
| 2 + 2 against 4 + 0: turn half of the personal part into a circle part | -0.025 +- 0.013 | -0.016 +- 0.005 |
| 2 + 2 against 2 + 0: add a circle part to a small personal part | +0.027 +- 0.010 | +0.003 +- 0.003 |
| 4 + 4 against 8 + 0: same size, half of it shared | +0.026 +- 0.010 | +0.003 +- 0.007 |
| 4 + 4 against 4 + 0 with 150 utterances kept per person | -0.002 +- 0.013 | -0.008 +- 0.003 |

- **In this simulation, circles do not help tell people apart.** Adding a circle part to the
  best setup changes nothing that can be measured (d' +0.006 +- 0.010). Turning half of the
  personal part into a circle part, the literal proposal, costs about 1.6 points on 1 utterance.
- **The reason is where the errors are.** The person's *group* is already found from a single
  utterance more than 99.7% of the time in every run. Every remaining error is a confusion with
  someone in the same circle, and inside a circle the shared part is identical for both people,
  so it cancels. Only the personal part can separate them.
- **A circle part is a cheaper way to add capacity than more personal rank.** 4 + 4 beats 8 + 0
  in d' by 0.026 +- 0.010, and 2 + 2 beats 2 + 0 by 0.027 +- 0.010. The shared components are
  estimated from 12 people's speech, so they add no noise. They also fit the speech slightly
  better (loss 1.81 against 1.83). They do not make agents sound more like their person; more
  personal rank does (0.66 at 8 + 0).
- **The three-level model is stable.** In all 48 runs the circles settled on exactly the 4
  hidden groups, even though sharing part of the embedding changes the distances that circles
  are formed from.
- **The first two seeds were misleading.** They showed +0.03 in d' for 4 + 4, inside my
  predicted range. Four more seeds moved it to +0.006. Differences of this size need six seeds.

| Prediction (P5, P6) | Outcome | Verdict |
| --- | --- | --- |
| 2 + 2 ties 4 + 0, within 0.04 in d' | -0.025 +- 0.013 | Held, and slightly worse on 1 utterance |
| 2 + 2 beats 2 + 0 by 0.03 or more in d' | +0.027 +- 0.010 | Just short; no gain in accuracy |
| 4 + 4 beats 4 + 0 by 0.02 to 0.06 in d' | +0.006 +- 0.010 | Wrong: no gain |
| 4 + 4 beats 8 + 0 | +0.026 +- 0.010 in d', tie on accuracy | Held |
| 4 + 2 lies between 4 + 0 and 4 + 4 | 1.05, below both, within noise | Not supported |
| Circles match the 4 groups in every run and stay stable | 4 circles, purity 1.00, in all 48 runs | Held |
| With 6 seeds the gain of 4 + 4 stays between 0 and +0.05 | +0.006 | Held |
| With 150 utterances kept, 4 + 4 beats 4 + 0 by 0.05 or more | -0.002 +- 0.013 | Wrong |

The 150-utterance test turned out to be a weak test of scarce data. The embedding keeps
learning from the stream of new speech, so keeping only the last 150 utterances cost just 0.07
in d' (1.00 against 1.07). It does not show what happens to a person who has said very little.

**So do circles matter?** Not for identification, in a world like this one where the group is
obvious from one utterance and everyone has plenty of speech. What they still do here: they are
the readout of who is similar, which is what matching runs on, and they come out equal to the
hidden groups at every population size. Where they could earn their place, untested: a
newcomer with a handful of utterances could start from their circle's part of the adapter
instead of from zero; and groups that differ too much for one network to serve.

## Round 5: population size, number of circles, and utterances

Oguz asked for scaling experiments over population size and the number of circles, and over
the number of utterances ("lower is better, but it is fine to wait for more data"). `grid.py`
runs 96, 192 and 384 people in hidden groups of 6, 12, 24 and 48 (2 to 64 circles), plus 768
people in groups of 12 and 48. Every cell is run with the best setup (adapter with 4 personal
components) and with the three-level adapter (4 personal + 4 circle), 2 seeds each, 52 runs.
Each run is tested every 50 rounds on 1, 2, 4, 8 and 16 utterances.

A number for every cell was written to `results/grid_predictions.jsonl` before any run (P7):
the true styles of that exact population, with every impostor's separability shrunk by one
factor, 0.85, fitted only on the earlier 48-person reference.

![Population, circle size and utterances](figures/grid.png)

### Right person from 1 utterance (measured, with the prediction in brackets)

| People per circle | 96 people | 192 people | 384 people | 768 people |
| --- | --- | --- | --- | --- |
| 6 | 0.76 (0.76) | 0.74 (0.73) | 0.75 (0.74) | |
| 12 | 0.65 (0.65) | 0.66 (0.65) | 0.65 (0.64) | 0.64 (0.64) |
| 24 | 0.56 (0.53) | 0.56 (0.55) | 0.54 (0.53) | |
| 48 | 0.46 (0.42) | 0.44 (0.42) | 0.45 (0.44) | 0.43 (0.42) |

### Accuracy by utterances heard (mean over population sizes)

| People per circle | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| 6 | 0.75 | 0.91 | 0.98 | 1.00 | 1.00 |
| 12 | 0.65 | 0.86 | 0.98 | 1.00 | 1.00 |
| 24 | 0.55 | 0.80 | 0.96 | 0.998 | 1.00 |
| 48 | 0.45 | 0.72 | 0.94 | 0.997 | 1.00 |

- **H7a held: circle size decides accuracy, population size and the number of circles do not.**
  At a fixed circle size, accuracy on 1 utterance moves by at most 0.024 from 96 to 768 people.
  At a fixed population, going from many circles of 6 to a few circles of 48 takes it from 0.75
  to 0.45. On 4 utterances the spread across populations is at most 0.010 for circles up to 24;
  for circles of 48 it drifts down from 0.955 at 96 people to 0.924 at 768, which is more than I
  predicted. No run lost to an outsider on 4 utterances, so that drift is inside the circle.
- **H7b held: the cost of a bigger circle is predictable.** Each doubling of the circle costs
  about 10 points on 1 utterance. Across the 14 cells the prediction is off by 0.012 on average
  on 1 utterance (at most 0.032) and by 0.008 on 4 utterances (at most 0.021, in the largest
  cell). The model does slightly better than predicted in large circles.
- **H7c held in part: 8 utterances are enough for 99% in every cell** (the lowest cell is 0.993),
  including circles of 48 among 768 people. 4 utterances reach 95% in circles up to 24 but not
  in circles of 48 (0.92 to 0.955), where I had predicted 0.95. 2 utterances reach 90% only in
  circles of 6.
- **H7d held: how much a person has said matters less than how much is heard.** After about 200
  utterances said per person, accuracy on 4 utterances is 0.95, 0.94, 0.90 and 0.85 for circles
  of 6 to 48; after 400 it is within 0.03 of its final value everywhere. Accuracy on 1
  utterance keeps rising to the end.
- **H7e held: the three-level adapter ties the all-personal one in every cell.** Over 24 paired
  runs it is +0.003 +- 0.002 on 1 utterance and -0.001 +- 0.002 on 4, with no trend in circle
  size (+0.003, +0.004, +0.001, +0.002 for circles of 6 to 48) and nothing early in training
  (0.000 +- 0.002 at round 50). Circles do not help differentiation at any population size,
  circle size or amount of speech tried here.
- **H7f held, and my one worry was wrong.** Circles found equal the hidden groups exactly in 50
  of 52 runs and are off by one in the other two, including the populations with only 2 groups
  of 48, where I expected the clustering to break.

### Listen until confident

"Lower is better, but it is fine to wait" is a stopping rule: after each utterance, name the
best candidate if it leads the runner-up by a margin (in nats of log-likelihood), otherwise
keep listening. Measured for 96 people, with predictions written first (P8):

| People per circle | Margin 4: utterances, accuracy | Margin 6: utterances, accuracy | Predicted for margin 6 | Fixed 4 utterances | Fixed 8 utterances |
| --- | --- | --- | --- | --- | --- |
| 6 | 1.9, 0.966 | 2.4, 0.993 | 2.5, 0.996 | 0.983 | 1.00 |
| 12 | 2.4, 0.971 | 2.9, 0.991 | 3.0, 0.997 | 0.978 | 1.00 |
| 24 | 2.7, 0.982 | 3.3, 0.996 | 3.5, 0.999 | 0.963 | 0.998 |
| 48 | 3.1, 0.982 | 3.8, 0.997 | 3.8, 0.999 | 0.955 | 0.998 |

- **Waiting only when it is needed more than halves the speech required.** 99% takes 2.4 to
  3.8 utterances on average, against 8 with a fixed number. Most people are named after one or
  two utterances and a few need more.
- **One margin works for every circle size.** A margin of 6 gives 99.1% to 99.7% in circles of 6
  to 48; the bigger circle is paid for in utterances (2.4 against 3.8), not in accuracy.
- **P8 held.** Average utterances were within 0.2 of every prediction. Accuracy came in slightly
  under the prediction, as expected, by up to 0.035 at the smallest margins.
- With the true styles in place of the model, the same rule needs 2.2 to 3.2 utterances, so
  the model costs a quarter to two thirds of an utterance.

### What this adds to the theory

Accuracy is set by two numbers that can be written down before training: how many people
share a circle, and how much is heard. Population size drops out, so a result at a few
hundred people carries over to larger populations with circles of the same size. The practical
rule is to keep listening until the best candidate leads by a fixed margin.

## What this does not show

- Everything is simulated. The "people" are bigram styles, and conversation length is a clean
  function of style similarity. Real people will be noisier on both counts.
- The model is tiny. The capacity result says the embedding should act at many sites, but how
  that carries over to a large pretrained model is untested.
- Two seeds per setting. Differences under 0.03 should be read as ties.
- The ceiling is not reached: the tuned multipliers use about half of the identity information
  in each utterance ((0.91 / 1.26)^2) and the adapter about two thirds ((1.04 / 1.26)^2). Against
  what 600 stored utterances allow (d' 1.15), the adapter is at about 80%.
- Circles did not improve identification here, either as the unit of weight averaging or as a
  shared part of the adapter (round 4). Their value would have to come from something this
  test does not measure, such as newcomers with little speech, privacy, communication cost, or
  better models for dissimilar groups.
- The best adapter rank depends on how people differ. Here each person is a full-rank change to
  a 32 x 32 table and 600 utterances are stored, and rank 4 to 8 is best. Real people and a
  large pretrained model will have a different optimum, to be found the same way: raise the
  rank until separability stops rising.

## Reproduce

    pip install -r requirements.txt
    python run.py --tuned                                                          # one tuned run, about 1 minute
    python sweep.py baseline capacity timescale spring data drift combo refine   # about 1 hour on 4 cores
    python scale.py --sizes 48 96 192 384 768                                      # about 1 hour
    python sweep.py levers192
    python run.py --adapter                                                        # adapter embedding, one shared network
    python sweep.py lora lora_follow                                               # round 3, about 20 minutes
    python data_ceiling.py                                                         # what the stored speech allows
    python sweep.py hier --seeds 0 1 2 3 4 5                                       # round 4, about 20 minutes
    python grid.py && python grid.py --sequential && python analyze_grid.py        # round 5, about 3.5 hours
    python scale.py --configs tuned_pop lora4_pop                                  # about 80 minutes
    python h1_check.py && python figures.py
