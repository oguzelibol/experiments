"""Metrics: can we find the right person from the embeddings, and why (or why not)?

Identification test. Take K unseen utterances from person p. Score them with a "reader"
network under every candidate embedding. p is identified if their own embedding gives the
best score. Two readers are used:

  post  the circle-averaged network (as it stands right after an averaging step). Everyone in a
        circle then shares the same weights, so the embedding is the only thing that tells
        circle members apart. This is the headline number.
  pre   the person's own private network just before averaging. If identity has leaked into
        the private weights, the embedding matters less and this number drops.

The same scores give the quantities the theory is built on: for a person p and an impostor q,
the per-utterance log-likelihood ratio has mean mu and standard deviation sigma, and
d' = mu / sigma is how separable q is from p on one utterance.
"""
import numpy as np
import torch

from model import nll, generate
from network import pairwise_dist, form_circles, average_params, average_circle_part


def ndtr(x):
    """Standard normal CDF."""
    return torch.special.ndtr(torch.as_tensor(x, dtype=torch.float64)).numpy()


def _rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(31)
GH_W = GH_W / GH_W.sum()


MARGINS = (1, 2, 3, 4, 6, 8)


def sequential(S, people, margins=MARGINS, starts=8):
    """Listen until confident. After each utterance, stop and name the best candidate if it
    leads the runner-up by at least `margin` nats of total log-likelihood; otherwise keep
    listening, for at most half of the test utterances, and then name the best candidate anyway.
    Each person is tested from several starting points in their utterances.
    Returns, per margin: mean utterances heard, accuracy, share never confident."""
    A, N, U = S.shape
    L = U // 2
    utt, acc, und = {m: [] for m in margins}, {m: [] for m in margins}, {m: [] for m in margins}
    for st in range(0, U, max(1, U // starts)):
        C = np.cumsum(np.take(S, np.arange(st, st + L) % U, axis=2), -1)      # (A, N, L)
        two = np.partition(C, 1, axis=1)
        lead, best = two[:, 1] - two[:, 0], C.argmin(1)                       # (A, L)
        for m in margins:
            hit = lead >= m
            stop = np.where(hit.any(1), hit.argmax(1), L - 1)
            utt[m].append(stop + 1), acc[m].append(best[np.arange(A), stop] == people), und[m].append(~hit.any(1))
    out = {}
    for m in margins:
        out[f"seq{m}_utt"] = float(np.mean(utt[m]))
        out[f"seq{m}_acc"] = float(np.mean(acc[m]))
        out[f"seq{m}_undecided"] = float(np.mean(und[m]))
    return out


def ident_stats(S, people, groups, Ks):
    """S: (A, N, U) summed NLL of eval person a's utterance u under candidate n's embedding."""
    A, N, U = S.shape
    out = {}
    own = S[np.arange(A), people]                                       # (A, U)
    inside = groups[None, :] == groups[people][:, None]                 # same hidden group
    inside[np.arange(A), people] = False
    outside = groups[None, :] != groups[people][:, None]
    for K in Ks:
        G = U // K
        SK = S[:, :, :G * K].reshape(A, N, G, K).sum(-1)
        ownK = own[:, :G * K].reshape(A, G, K).sum(-1)
        best = SK.argmin(1)                                           # (A, G)
        out[f"id{K}"] = float((best == people[:, None]).mean())
        out[f"gid{K}"] = float((groups[best] == groups[people][:, None]).mean())
        # Beat every impostor from your own group / from every other group.
        out[f"win_in{K}"] = float((np.where(inside[:, :, None], SK, np.inf).min(1) > ownK).mean())
        out[f"win_out{K}"] = float((np.where(outside[:, :, None], SK, np.inf).min(1) > ownK).mean())
    llr = S - own[:, None, :]                                           # > 0 means impostor is worse
    mu, sd = llr.mean(-1), llr.std(-1) + 1e-9
    dp = mu / sd
    dp[np.arange(A), people] = np.inf
    # Theory: predicted accuracy from the d' of every impostor. Impostor scores share the true
    # person's own score, so they are correlated (rho); integrate over that shared part.
    near = np.argsort(dp, 1)[:, :8]
    rho = np.mean([np.corrcoef(llr[a, near[a]])[np.triu_indices(8, 1)].mean() for a in range(A)])
    rho = float(np.clip(rho, 0.0, 0.95))
    for K in Ks:
        z = (np.sqrt(K) * dp[:, :, None] + np.sqrt(rho) * GH_X) / np.sqrt(1 - rho)   # (A, N, nodes)
        logp = np.log(ndtr(z) + 1e-300).sum(1)                                    # (A, nodes)
        out[f"pred{K}"] = float((np.exp(logp) * GH_W).sum(1).mean())
    out["rho_imp"] = rho
    out["dprime"] = float(np.median(dp.min(1)))                        # nearest impostor, typical person
    out.update(sequential(S, people))
    return out, mu


class Evaluator:
    def __init__(self, pop, n_eval=48, n_utt=24, Ks=(1, 4, 12), n_gen=6, seed=123):
        self.pop, self.Ks, self.n_gen = pop, Ks, n_gen
        rng = np.random.default_rng(seed)
        self.people = np.sort(rng.choice(pop.n, min(n_eval, pop.n), replace=False))
        A, self.U = len(self.people), n_utt
        toks, _ = pop.utterances(np.repeat(self.people, n_utt), rng=rng)
        self.x = torch.as_tensor(toks).view(A, n_utt, pop.T)
        self.ntok = float((toks[:, 1:] >= 0).sum() / len(toks))
        S_true = -pop.loglik_all(toks).reshape(pop.n, A, n_utt).transpose(1, 0, 2)   # (A, N, U)
        self.oracle, self.mu_true = ident_stats(S_true, self.people, pop.groups, Ks)
        self.nll_true = float(S_true[np.arange(A), self.people].mean() / (self.ntok - 1))
        same = pop.groups[self.people][:, None] == pop.groups[None, :]
        same[np.arange(A), self.people] = False
        self.same = same                                                # within-group impostors

    @torch.no_grad()
    def scores(self, P, E):
        """(A, N, U) summed NLL using reader a's weights and every candidate embedding."""
        A, N, U, T = len(self.people), E.shape[0], self.U, self.x.shape[-1]
        out = np.zeros((A, N, U), dtype=np.float32)
        chunk = max(1, int(6e5 // (N * U * T)))   # keeps peak memory near 0.5 GB
        if "la_tok" in P:
            # With an adapter the embedding changes the weights, so each (reader, candidate) pair
            # is its own network copy: reader a's weights with candidate n's adapter folded in.
            for s in range(0, A, chunk):
                ids = torch.as_tensor(self.people[s:s + chunk])
                Pa = {k: v[ids].repeat_interleave(N, 0) for k, v in P.items()}
                x = self.x[s:s + chunk].repeat_interleave(N, 0)             # (a*N, U, T)
                S = nll(Pa, x, E.repeat(len(ids), 1)[:, None], per_token=False)
                out[s:s + chunk] = S.view(len(ids), N, U).numpy()
            return out
        gains = E.repeat_interleave(U, 0)[None]                         # (1, N*U, n_emb)
        for s in range(0, A, chunk):
            ids = torch.as_tensor(self.people[s:s + chunk])
            Pa = {k: v[ids] for k, v in P.items()}
            x = self.x[s:s + chunk].repeat(1, N, 1)                     # (a, N*U, T)
            out[s:s + chunk] = nll(Pa, x, gains.expand(len(ids), -1, -1), per_token=False).view(len(ids), N, U).numpy()
        return out

    @torch.no_grad()
    def __call__(self, net):
        pop, people, A = self.pop, self.people, len(self.people)
        m = {}
        # Readers: private networks as they are (pre), and after an averaging step (post).
        labels = form_circles(net.E, net.cfg.circle_threshold)
        P_post = {k: v.clone() for k, v in net.P.items()}
        average_params(P_post, net.E, labels, net.cfg)
        E_post = net.E
        if getattr(net, "cmask", None) is not None:      # circle members share the circle part
            E_post = net.E.clone()
            average_circle_part(E_post, labels, net.cmask)
        for name, P, E in (("post", P_post, E_post), ("pre", net.P, net.E)):
            S = self.scores(P, E)
            st, mu = ident_stats(S, people, pop.groups, self.Ks)
            for k, v in st.items():
                m[f"{k}_{name}"] = v
            m[f"nll_{name}"] = float(S[np.arange(A), people].mean() / self.ntok)
            # Efficiency: share of the true separability between two people that the model captures.
            m[f"eff_in_{name}"] = float(mu[self.same].mean() / self.mu_true[self.same].mean())
        for K in self.Ks:
            m[f"oracle{K}"] = self.oracle[f"id{K}"]
        m["oracle_dprime"] = self.oracle["dprime"]
        for k, v in self.oracle.items():
            if k.startswith("seq"):
                m[f"oracle_{k}"] = v
        m["nll_true"] = self.nll_true

        # Structure: do embedding distances and circles reflect hidden styles and groups?
        D = pairwise_dist(net.E).numpy()
        n = pop.n
        iu = np.triu_indices(n, 1)
        if len(iu[0]) > 20000:
            pick = np.random.default_rng(0).choice(len(iu[0]), 20000, replace=False)
            iu = (iu[0][pick], iu[1][pick])
        same = (pop.groups[:, None] == pop.groups[None, :])[iu]
        m["rho"] = spearman(D[iu], pop.D[iu])
        m["d_in"], m["d_out"] = float(D[iu][same].mean()), float(D[iu][~same].mean())
        m["d_nn"] = float(np.sort(D + np.eye(n) * 1e9, 1)[:, 0].mean())    # nearest-neighbour distance
        m["circles"] = int(labels.max() + 1)
        purity = lambda lab: float(sum(np.bincount(pop.groups[lab == c]).max() for c in range(lab.max() + 1)) / n)
        m["purity"] = purity(labels)
        # Readouts that do not depend on the clustering threshold used in training: is each person's
        # nearest embedding in their own hidden group, and what would other thresholds give?
        m["nn_group"] = float((pop.groups[(D + np.eye(n) * 1e9).argmin(1)] == pop.groups).mean())
        for thr in (0.7, 0.8, 0.9):
            lab = form_circles(net.E, thr)
            m[f"circles_t{round(thr * 100)}"], m[f"purity_t{round(thr * 100)}"] = int(lab.max() + 1), purity(lab)

        # AI-to-AI fidelity: when people are offline their agents talk. Is an agent's own speech
        # most typical of its own person (or at least its group) among all real people?
        ids = torch.as_tensor(people)
        gens = generate({k: v[ids] for k, v in P_post.items()}, E_post[ids], self.n_gen).numpy()
        gens = gens.reshape(A * self.n_gen, -1)
        best = pop.loglik_all(gens).argmax(0).reshape(A, self.n_gen)
        m["ai_person"] = float((best == people[:, None]).mean())
        m["ai_group"] = float((pop.groups[best] == pop.groups[people][:, None]).mean())

        m["utt_seen"] = float(net.seen.mean())      # speech contributed per person so far
        if net.recent:
            sec, same_g = zip(*net.recent)
            m["conv_sec"] = float(np.mean(sec))
            m["match_in_group"] = float(np.mean(same_g))
        return m
