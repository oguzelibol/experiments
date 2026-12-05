"""Run a named experiment: a list of settings x seeds, in parallel, appending to results/<name>.jsonl.

    python sweep.py capacity --seeds 0 1 --workers 4
"""
import argparse
import json
import os
from multiprocessing import Pool

from run import run

BASE = {"rounds": 200, "log_every": 200}

S = {"emb_sites": "layers+gi+gh"}
T = {"emb_lr": 0.01, "avg_every": 1}

TA = {**T, "anchor": 1.0, "history_cap": 600}
TUNED_SET = {**S, **TA}
ADAPTER = {**TA, "emb_sites": "lora4", "avg_scope": "population", "anchor": 20.0, "circle_threshold": 0.8}

EXPERIMENTS = {
    "baseline": [{}],
    # H2 capacity
    "capacity": [{"emb_sites": s, "d": d} for d in (24, 48, 96) for s in ("layers", "layers+gi", "layers+gi+gh")]
                + [{"vocab": v} for v in (16, 24)],
    # H3 timescales
    "timescale": [{"emb_lr": e, "lr": l} for l in (1e-3, 3e-3) for e in (0.003, 0.01, 0.03, 0.1, 0.3)]
                 + [{"avg_every": a} for a in (2, 5, 25, 50)],
    # H4 spring
    "spring": [{"social": False}]
              + [{"d_near": v} for v in (0.0, 0.1, 0.15, 0.25)]
              + [{"anchor": v} for v in (0.0, 1.0, 20.0, 80.0)]
              + [{"good_seconds": v} for v in (15.0, 70.0, 120.0)]
              + [{"k_pull": 0.0}, {"k_push": 0.0}, {"k_push": 4.0}],
    # H7 (added after round 1): reader drift. Weight learning rate x averaging interval, with a
    # slow embedding; plus how much is mixed, and how much local training happens between averages.
    "drift": [{"emb_lr": 0.01, "lr": l, "avg_every": a} for l in (3e-4, 1e-3, 3e-3) for a in (1, 2, 5, 10)]
             + [{"emb_lr": 0.01, "avg_every": 2, "outer_mix": o} for o in (0.0, 1.0)]
             + [{"emb_lr": 0.01, "avg_every": 2, "local_steps": s} for s in (1, 8)]
             + [{"emb_lr": 0.01, "avg_every": 2, "x_matches": x} for x in (1, 4)],
    # Combining the levers (predictions in PREDICTIONS.md were written first).
    # S = bigger embedding, T = slow embedding + average every round, A = weak anchor + longer history.
    "combo": [{"anchor": 1.0, "history_cap": 600},
              {**S, **T}, {**S, "anchor": 1.0, "history_cap": 600}, {**T, "anchor": 1.0, "history_cap": 600},
              {**S, **T, "anchor": 1.0, "history_cap": 600},
              {**S, **T, "anchor": 1.0, "history_cap": 600, "lr": 1e-3},
              {**S, **T, "anchor": 1.0, "history_cap": 600, "d": 96}],
    # One-at-a-time changes around the tuned setting: is it a local optimum, and do the spring
    # settings matter once everything else is tuned?
    "refine": [{**TUNED_SET, **v} for v in (
        {"emb_lr": 0.003}, {"emb_lr": 0.03}, {"lr": 6e-3}, {"anchor": 0.0}, {"anchor": 3.0},
        {"social": False}, {"good_seconds": 25.0}, {"good_seconds": 60.0}, {"d_near": 0.15},
        {"k_push": 0.0}, {"social_lr": 0.4}, {"explore": 0.0}, {"explore": 0.5}, {"outer_mix": 1.0})],
    # Do the two main levers still work on a larger population (192 people, 16 groups)?
    "levers192": [{"n_people": 192, "n_groups": 16, **v} for v in (S, T)],
    # P2 (PREDICTIONS.md): population-wide averaging, and a LoRA adapter as the person embedding.
    "lora": [{**TUNED_SET, "avg_scope": "population"}]
            + [{**TA, "emb_sites": f"lora{r}"} for r in (1, 2, 4, 8, 16)]
            + [{**TA, "emb_sites": f"layers+gi+gh+lora{r}"} for r in (4, 8)]
            + [{**TA, "emb_sites": f"lora{r}", "avg_scope": "population"} for r in (4, 8)]
            + [{"emb_sites": "lora4"}],
    # P3 (PREDICTIONS.md): how robust is the adapter embedding, and what limits it?
    "lora_follow": [{**TA, "emb_sites": "lora4", "avg_every": a} for a in (10, 50)]
                   + [{**TA, "emb_sites": "lora4", "averaging": False}]
                   + [{**TA, "emb_sites": "lora4", "avg_scope": "population", "rounds": 400, "log_every": 400}]
                   + [{**TA, "emb_sites": "lora4", "emb_lr": e} for e in (0.003, 0.03)]
                   + [{**TA, "emb_sites": "lora4", "avg_scope": "population", "anchor": 20.0}],
    # P5 (PREDICTIONS.md): a three-level adapter. Some rank components are personal, some are
    # shared by the circle (averaged inside it), and the network is shared by everyone.
    "hier": [{**ADAPTER, "emb_sites": f"lora{p + c}", "circle_rank": c} for p, c in ((2, 2), (4, 4), (4, 2), (2, 0), (8, 0), (4, 0))]
            + [{**ADAPTER, "emb_sites": f"lora{4 + c}", "circle_rank": c, "history_cap": 150} for c in (0, 4)],
    # H5 data
    "data": [{"history_cap": h, "emb_sites": s} for s in ("layers", "layers+gi+gh") for h in (75, 150, 600)],
}


def job(args):
    name, over, seed, threads = args
    full = {**BASE, **over, "seed": seed}
    res = run(full, threads=threads)
    return {"exp": name, "set": over, "seed": seed, "seconds": round(res["seconds"]), **res["logs"][-1]}


def run_experiment(name, settings, seeds, workers=4, threads=1, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(json.dumps(r["set"], sort_keys=True), r["seed"]) for r in map(json.loads, open(path))}
    jobs = [(name, s, seed, threads) for s in settings for seed in seeds
            if (json.dumps(s, sort_keys=True), seed) not in done]
    with Pool(workers) as pool, open(path, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(name, r["set"], "seed", r["seed"], f"id4_post={r['id4_post']:.3f} eff_in={r['eff_in_post']:.3f} ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+", choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for n in args.names:
        run_experiment(n, EXPERIMENTS[n], args.seeds, args.workers)
