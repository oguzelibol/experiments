"""Population size x circle size x utterances heard, for the adapter setups.

Every cell is a population of n people in hidden groups of `size` (so n / size circles are there
to be found). Each run is evaluated every 50 rounds, on 1, 2, 4, 8 and 16 utterances, which gives
accuracy as a function of how much a person has said so far and of how much the listener hears.

Before any run starts, a prediction for every cell is written to results/grid_predictions.jsonl
(see PREDICTIONS.md, P7): the true hidden styles of that population, with every impostor's
separability shrunk by one factor F that was fitted on the 48-person, 4-group reference only.

    python grid.py --predict          # predictions only (seconds)
    python grid.py                    # predictions, then all runs (about 2.5 hours on 4 cores)
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from personas import Population
from evaluate import Evaluator, ident_stats
from run import run

EVAL = {"Ks": (1, 2, 4, 8, 16), "n_utt": 48}
SETUPS = {"4+0": {}, "4+4": {"emb_sites": "lora8", "circle_rank": 4}}     # personal + circle rank
CELLS = [(n, s) for n in (96, 192, 384) for s in (6, 12, 24, 48)]
BIG = [(768, 12), (768, 48)]            # 4+0 only
F = 0.85                                # see fit_f(): model separability / true separability
CURVE = ("round", "utt_seen", "dprime_post", "circles", "purity", "nn_group", "ai_person") + tuple(f"id{K}_post" for K in EVAL["Ks"])


def true_scores(pop, ev):
    toks = ev.x.numpy().reshape(-1, ev.x.shape[-1])
    return -pop.loglik_all(toks).reshape(pop.n, len(ev.people), ev.U).transpose(1, 0, 2)   # (A, N, U)


def shrunk(S, people, f):
    """Scores of an observer whose mean separation from every impostor is f times the true one."""
    own = S[np.arange(len(people)), people][:, None, :]
    mu = (S - own).mean(-1, keepdims=True)
    return S - (1 - f) * mu


def predict(n, size, seeds, f=F):
    out = {"n": n, "size": size, "groups": n // size, "f": f}
    stats = []
    for seed in seeds:
        pop = Population(n, n // size, seed=seed)
        ev = Evaluator(pop, **EVAL)
        st, _ = ident_stats(shrunk(true_scores(pop, ev), ev.people, f), ev.people, pop.groups, EVAL["Ks"])
        stats.append({**{f"id{K}_post": st[f"id{K}"] for K in EVAL["Ks"]}, "dprime_post": st["dprime"],
                      **{f"oracle{K}": ev.oracle[f"id{K}"] for K in EVAL["Ks"]}})
    out.update({k: float(np.mean([s[k] for s in stats])) for k in stats[0]})
    return out


def predict_sequential(n, size, seeds, f=F):
    out = {"n": n, "size": size, "f": f}
    stats = []
    for seed in seeds:
        pop = Population(n, n // size, seed=seed)
        ev = Evaluator(pop, **EVAL)
        st, _ = ident_stats(shrunk(true_scores(pop, ev), ev.people, f), ev.people, pop.groups, EVAL["Ks"])
        stats.append({k: v for k, v in st.items() if k.startswith("seq")})
    out.update({k: float(np.mean([s[k] for s in stats])) for k in stats[0]})
    return out


def fit_f():
    """F on the reference only: 48 people in 4 groups, where the 4+0 adapter measured d' 1.065."""
    for f in (0.75, 0.8, 0.85, 0.9, 0.95):
        ds = []
        for seed in range(6):
            pop = Population(48, 4, seed=seed)
            ev = Evaluator(pop)
            ds.append(ident_stats(shrunk(true_scores(pop, ev), ev.people, f), ev.people, pop.groups, ev.Ks)[0])
        print(f, {k: round(float(np.mean([d[k] for d in ds])), 3) for k in ("id1", "id4", "dprime")})


def job(args):
    setup, n, size, seed = args
    base = json.load(open("tuned_adapter.json"))
    over = {**base, **SETUPS[setup], "n_people": n, "n_groups": n // size, "seed": seed, "rounds": 200, "log_every": 50}
    res = run(over, threads=1, eval_kw=EVAL)
    return {"exp": "grid", "set": {"setup": setup, "n": n, "circle_size": size}, "setup": setup, "n": n, "size": size,
            "groups": n // size, "seed": seed, "seconds": round(res["seconds"]),
            "curve": [{k: m[k] for k in CURVE} for m in res["logs"]], **res["logs"][-1]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--sequential", action="store_true", help="listen-until-confident test: 96 people, every circle size, 4+0")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.fit:
        fit_f()
        raise SystemExit
    os.makedirs("results", exist_ok=True)
    if args.sequential:
        path, ppath = "results/sequential.jsonl", "results/sequential_predictions.jsonl"
        cells = [(96, s) for s in (6, 12, 24, 48)]
        if not os.path.exists(ppath):
            with open(ppath, "w") as f:
                for n, s in cells:
                    p = predict_sequential(n, s, args.seeds)
                    f.write(json.dumps(p) + "\n")
                    print("PREDICT", {k: round(v, 3) if isinstance(v, float) else v for k, v in p.items() if "undecided" not in k}, flush=True)
        if args.predict:
            raise SystemExit
        done = {(r["n"], r["size"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        jobs = [("4+0", n, s, seed) for n, s in cells for seed in args.seeds if (n, s, seed) not in done]
        with Pool(args.workers) as pool, open(path, "a") as f:
            for r in pool.imap(job, jobs, chunksize=1):
                r["exp"] = "sequential"
                f.write(json.dumps(r) + "\n")
                f.flush()
                print("RESULT n", r["n"], "size", r["size"], "seed", r["seed"],
                      {k: round(v, 3) for k, v in r.items() if k.startswith("seq") and k.endswith("_post") and "undecided" not in k}, flush=True)
        raise SystemExit
    path, ppath = "results/grid.jsonl", "results/grid_predictions.jsonl"
    if not os.path.exists(ppath):
        with open(ppath, "w") as f:
            for n, s in CELLS + BIG:
                p = predict(n, s, args.seeds)
                f.write(json.dumps(p) + "\n")
                print("PREDICT", {k: round(v, 3) if isinstance(v, float) else v for k, v in p.items() if not k.startswith("oracle")}, flush=True)
    if args.predict:
        raise SystemExit
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    done = {(r["setup"], r["n"], r["size"], r["seed"]) for r in rows}
    jobs = [(su, n, s, seed) for n, s in CELLS for su in SETUPS for seed in args.seeds] + [("4+0", n, s, seed) for n, s in BIG for seed in args.seeds]
    jobs = sorted((j for j in jobs if j not in done), key=lambda j: j[1])
    with Pool(args.workers) as pool, open(path, "a") as f:
        for r in pool.imap(job, jobs, chunksize=1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print("RESULT", r["setup"], "n", r["n"], "size", r["size"], "seed", r["seed"],
                  {k: round(r[k], 3) for k in ("id1_post", "id4_post", "id16_post", "dprime_post", "circles", "purity")}, f"({r['seconds']}s)", flush=True)
