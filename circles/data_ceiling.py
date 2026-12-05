"""How well could *any* learner identify people from the speech it has seen?

The "best possible" row in THEORY.md scores utterances with the true hidden styles. A learner
never has those: it has a few hundred utterances per person. This script fits each person's
bigram table directly from n utterances (counts shrunk toward a prior) and runs the same
identification test, which gives the ceiling set by the amount of data alone.

    python data_ceiling.py --n 150 300 600 2400
"""
import argparse
import json

import numpy as np

from personas import Population
from evaluate import Evaluator, ident_stats


def fit(pop, n_utt, alpha, prior, rng):
    """Smoothed bigram tables from n_utt utterances per person. prior: "pool" (everyone's mean)
    or "group" (mean of the person's hidden group, which circles recover)."""
    toks, _ = pop.utterances(np.repeat(np.arange(pop.n), n_utt), rng=rng)
    a, b = toks[:, :-1], toks[:, 1:]
    ok = b >= 2
    who = np.repeat(np.arange(pop.n), n_utt)[:, None].repeat(a.shape[1], 1)
    C = np.zeros((pop.n, pop.v, pop.v - 2))
    np.add.at(C, (who[ok], a[ok], b[ok] - 2), 1)
    if prior == "group":
        G = np.stack([C[pop.groups == g].sum(0) for g in range(pop.g)])[pop.groups]
    else:
        G = C.sum(0, keepdims=True).repeat(pop.n, 0)
    G = (G + 0.01) / (G + 0.01).sum(-1, keepdims=True)
    return np.log((C + alpha * G) / (C.sum(-1, keepdims=True) + alpha))


def evaluate(pop, ev, logP):
    toks = ev.x.numpy().reshape(-1, ev.x.shape[-1])
    a, b = toks[:, :-1], toks[:, 1:]
    ok = b >= 2
    ll = (logP[:, np.where(ok, a, 0), np.where(ok, b - 2, 0)] * ok[None]).sum(-1)      # (n, A*U)
    S = -ll.reshape(pop.n, len(ev.people), ev.U).transpose(1, 0, 2)
    return ident_stats(S, ev.people, pop.groups, ev.Ks)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[150, 300, 600, 2400])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()
    out = []
    for n in args.n:
        for prior in ("pool", "group"):
            best = None
            for alpha in (1, 3, 10, 30, 100):
                rs = []
                for seed in args.seeds:
                    pop = Population(48, 4, seed=seed)
                    ev = Evaluator(pop)
                    rs.append(evaluate(pop, ev, fit(pop, n, alpha, prior, np.random.default_rng(seed + 77))))
                row = {"n_utt": n, "prior": prior, "alpha": alpha,
                       **{k: float(np.mean([r[k] for r in rs])) for k in ("id1", "id4", "id12", "dprime")}}
                if best is None or row["dprime"] > best["dprime"]:
                    best = row
            out.append(best)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in best.items()}), flush=True)
    rs = [Evaluator(Population(48, 4, seed=s)).oracle for s in args.seeds]
    print("true styles", {k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("id1", "id4", "id12", "dprime")})
    with open("results/data_ceiling.json", "w") as f:
        json.dump(out, f, indent=1)
