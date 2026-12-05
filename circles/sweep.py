"""Run a named experiment: a list of settings x seeds, in parallel, appending to results/<name>.jsonl.

    python sweep.py capacity --seeds 0 1 --workers 4
"""
import argparse
import json
import os
from multiprocessing import Pool

from run import run

BASE = {"rounds": 200, "log_every": 200}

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
