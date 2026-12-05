"""Simulated people.

Each person has a hidden speaking style: a bigram (Markov) distribution over a
small vocabulary. People belong to hidden groups; a person's style is the
group's style plus a personal perturbation. The simulator only uses these
hidden styles to (a) generate what a person says and (b) decide how long a
conversation between two people lasts. The learning system never sees them.
"""
import numpy as np

BOS, EOS = 0, 1


class Population:
    def __init__(self, n_people=48, n_groups=4, vocab=32, group_scale=2.5,
                 person_scale=1.0, utt_len=(6, 16), seed=0):
        self.rng = np.random.default_rng(seed)
        self.n, self.g, self.v = n_people, n_groups, vocab
        self.utt_len = utt_len
        self.groups = np.arange(n_people) % n_groups
        base = self.rng.normal(0, group_scale, (n_groups, vocab, vocab))
        logits = base[self.groups] + self.rng.normal(0, person_scale, (n_people, vocab, vocab))
        logits[:, :, BOS] = -1e9  # never emit BOS
        p = np.exp(logits - logits.max(-1, keepdims=True))
        self.P = p / p.sum(-1, keepdims=True)  # (n, v, v) transition matrices
        self.D = self._style_distance()
        off = self.D[~np.eye(self.n, dtype=bool)]
        self.d_lo, self.d_hi = np.percentile(off, 10), np.percentile(off, 90)

    def _style_distance(self):
        logP = np.log(self.P[:, 1:, 2:] + 1e-12)  # rows a person can be in, tokens they emit
        P = self.P[:, 1:, 2:]
        D = np.zeros((self.n, self.n))
        for i in range(self.n):
            kl_ij = (P[i] * (logP[i] - logP)).sum(-1).mean(-1)
            D[i] = kl_ij
        return 0.5 * (D + D.T)

    def utterance(self, i):
        length = self.rng.integers(*self.utt_len)
        toks, t = [BOS], BOS
        for _ in range(length):
            t = self.rng.choice(self.v - 2, p=self._row(i, t)) + 2
            toks.append(t)
        return toks + [EOS]

    def _row(self, i, t):
        r = self.P[i, t, 2:]
        return r / r.sum()

    def continue_prob(self, i, j):
        """Similar people keep talking longer (hidden from the learner)."""
        x = (self.D[i, j] - self.d_lo) / (self.d_hi - self.d_lo + 1e-9)
        return float(np.clip(0.95 - 0.6 * x, 0.2, 0.95))

    def converse(self, i, j, max_turns=20):
        """Real people talk. Returns (#turns, utterances_by_i, utterances_by_j)."""
        p = self.continue_prob(i, j)
        ui, uj, turns = [], [], 0
        while turns < max_turns:
            (ui if turns % 2 == 0 else uj).append(self.utterance(i if turns % 2 == 0 else j))
            turns += 1
            if self.rng.random() > p:
                break
        return turns, ui, uj

    def loglik(self, i, toks):
        """Log-likelihood of a token sequence under person i's true style."""
        ll = 0.0
        for a, b in zip(toks[:-1], toks[1:]):
            if b in (BOS, EOS):
                continue
            ll += np.log(self._row(i, a)[b - 2] + 1e-12)
        return ll
