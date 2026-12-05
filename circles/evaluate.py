"""Metrics for the circles hypothesis."""
import random
import numpy as np
import torch

from model import pad


def _rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


class Evaluator:
    def __init__(self, pop, n_heldout=12, n_gen=6, seed=123):
        self.pop = pop
        state = pop.rng.bit_generator.state
        pop.rng = np.random.default_rng(seed)
        self.heldout = [[pop.utterance(i) for _ in range(n_heldout)] for i in range(pop.n)]
        pop.rng = np.random.default_rng()
        pop.rng.bit_generator.state = state
        self.n_gen = n_gen

    @torch.no_grad()
    def __call__(self, net):
        pop, n = self.pop, self.pop.n
        E = torch.stack([a.emb.detach() for a in net.agents])          # (n, L+1, d)
        # Identification: person p's held-out text, scored by agent p's network with every embedding.
        nll = np.zeros((n, n))
        for p in range(n):
            x = pad(self.heldout[p])
            k = x.size(0)
            xs = x.repeat(n, 1)
            gains = E.repeat_interleave(k, 0)
            nll[p] = net.agents[p].model.nll(xs, gains, reduce=False).view(n, k).mean(1).numpy()
        best = nll.argmin(1)
        ident = float((best == np.arange(n)).mean())
        group_ident = float((pop.groups[best] == pop.groups).mean())
        own = float(np.diag(nll).mean())
        other = float(nll[~np.eye(n, dtype=bool)].mean())
        true_nll = float(np.mean([-pop.loglik(p, u) / (len(u) - 2)
                                  for p in range(n) for u in self.heldout[p]]))

        # Structure: do embedding distances and circles reflect hidden styles and groups?
        D = net.distances().numpy()
        iu = np.triu_indices(n, 1)
        rho = spearman(D[iu], pop.D[iu])
        same = (pop.groups[:, None] == pop.groups[None, :])[iu]
        d_in, d_out = float(D[iu][same].mean()), float(D[iu][~same].mean())
        purity = sum(np.bincount(pop.groups[c]).max() for c in net.circles) / n

        # AI-to-AI fidelity: when people are offline, their agents talk. What fraction of an
        # agent's generated utterances is most likely, among all real people, to be its own person's?
        hits = ghits = 0
        for p in range(n):
            gens = net.agents[p].model.generate(net.agents[p].emb.detach(), n=self.n_gen)
            for g in gens:
                if len(g) < 3:
                    continue
                ll = [pop.loglik(q, g) for q in range(n)]
                hits += int(np.argmax(ll) == p)
                ghits += int(pop.groups[int(np.argmax(ll))] == pop.groups[p])
        fidelity = hits / (n * self.n_gen)
        group_fidelity = ghits / (n * self.n_gen)

        lens = [t for _, _, t in net.conv_lengths[-500:]]
        return {"ident": ident, "group_ident": group_ident, "nll_own": own, "nll_other": other,
                "nll_true": true_nll, "rho": rho, "d_in": d_in, "d_out": d_out, "circles": len(net.circles), "purity": float(purity),
                "ai_fidelity": fidelity, "ai_group_fidelity": group_fidelity, "conv_sec": float(np.mean(lens)) if lens else 0.0}
