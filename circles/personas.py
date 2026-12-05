"""Simulated people (vectorised).

Each person has a hidden speaking style: a bigram (Markov) distribution over a small
vocabulary. People belong to hidden groups; a person's style is the group's style plus a
personal perturbation. The simulator uses these hidden styles only to (a) generate what a
person says and (b) decide how long a conversation between two people lasts. The learning
system never sees them.
"""
import numpy as np

BOS, EOS = 0, 1


class Population:
    def __init__(self, n_people=48, n_groups=4, vocab=32, group_scale=2.5,
                 person_scale=1.0, utt_len=(6, 16), seed=0):
        self.rng = np.random.default_rng(seed)
        self.n, self.g, self.v = n_people, n_groups, vocab
        self.utt_len = utt_len
        self.T = utt_len[1] + 1                      # BOS + up to (hi-1) tokens + EOS
        self.groups = np.arange(n_people) % n_groups
        base = self.rng.normal(0, group_scale, (n_groups, vocab, vocab - 2))
        logits = base[self.groups] + self.rng.normal(0, person_scale, (n_people, vocab, vocab - 2))
        R = np.exp(logits - logits.max(-1, keepdims=True))
        self.R = R / R.sum(-1, keepdims=True)        # (n, prev token, emitted token - 2)
        self.logR = np.log(self.R + 1e-12)
        self.cum = np.cumsum(self.R, -1)
        self.D = self._style_distance()
        same = self.groups[:, None] == self.groups[None, :]
        off = ~np.eye(self.n, dtype=bool)
        self.d_in = self.D[same & off].mean()        # typical distance inside a group
        self.d_out = self.D[~same].mean()            # typical distance across groups
        x = (self.D - self.d_in) / (self.d_out - self.d_in)
        # Similar people keep talking longer (hidden from the learner).
        self.cont = np.clip(0.95 - 0.6 * x, 0.2, 0.95)

    def _style_distance(self):
        rows = [BOS] + list(range(2, self.v))        # contexts a person can be in
        R = self.R[:, rows].reshape(self.n, -1)
        L = self.logR[:, rows].reshape(self.n, -1)
        kl = ((R * L).sum(1)[:, None] - R @ L.T) / len(rows)
        return 0.5 * (kl + kl.T)

    def utterances(self, persons, rng=None):
        """One utterance per entry of `persons`. Returns (tokens (B, T) padded with -1, lengths)."""
        rng = rng or self.rng
        persons = np.asarray(persons)
        B = len(persons)
        L = rng.integers(self.utt_len[0], self.utt_len[1], B)
        toks = np.full((B, self.T), -1, dtype=np.int64)
        toks[:, 0] = BOS
        prev = np.zeros(B, dtype=np.int64)
        for t in range(1, self.utt_len[1]):
            u = rng.random(B)
            nxt = np.minimum((self.cum[persons, prev] < u[:, None]).sum(1), self.v - 3) + 2
            act = t <= L
            toks[act, t] = nxt[act]
            prev = np.where(act, nxt, prev)
        toks[np.arange(B), L + 1] = EOS
        return toks, L

    def converse(self, pairs, max_turns=20, sec_per_token=0.4):
        """Real people talk, all pairs at once.
        Returns dict(turns (M,), seconds (M,), owners (U,), toks (U, T))."""
        pairs = np.asarray(pairs)
        p = self.cont[pairs[:, 0], pairs[:, 1]]
        turns = np.minimum(self.rng.geometric(1 - p), max_turns)
        n_i, n_j = (turns + 1) // 2, turns // 2
        owners = np.concatenate([np.repeat(pairs[:, 0], n_i), np.repeat(pairs[:, 1], n_j)])
        pair_ix = np.concatenate([np.repeat(np.arange(len(pairs)), n_i), np.repeat(np.arange(len(pairs)), n_j)])
        toks, L = self.utterances(owners)
        seconds = sec_per_token * np.bincount(pair_ix, weights=L, minlength=len(pairs))
        return {"turns": turns, "seconds": seconds, "owners": owners, "toks": toks}

    def loglik_all(self, toks):
        """True log-likelihood of each utterance under every person. toks (B, T) -> (n, B)."""
        a, b = toks[:, :-1], toks[:, 1:]
        valid = b >= 2
        ll = self.logR[:, np.where(valid, a, 0), np.where(valid, b - 2, 0)]   # (n, B, T-1)
        return (ll * valid[None]).sum(-1)
