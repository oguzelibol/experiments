"""Grow the population step by step, predicting each step from the one before it.

Groups stay at 12 people, so a larger population means more groups. Before the runs at size N
start, the prediction for N is computed from the finished runs at N/2 and appended to
results/scale_predictions.jsonl:

    acc(N)    = acc(N/2) * win_out(N/2) ** ((N - 12) / (N/2 - 12) - 1)
    win_in(N) = win_in(N/2)

    python scale.py --sizes 48 96 192 384 768 --seeds 0 1
"""
import argparse
import json
import os
from multiprocessing import Pool

from run import run

GROUP = 12
BASELINE = {}
TUNED = {}   # filled in from tuned.json
TUNED_POP = {"avg_scope": "population"}          # tuned, one mean for the whole population
# Rank-4 adapter as the embedding, one shared network. Anchor 20 and threshold 0.8 keep the
# circles readable (see THEORY.md); under population-wide averaging the threshold is a readout only.
LORA_POP = {"avg_scope": "population", "anchor": 20.0, "circle_threshold": 0.8}
CONFIGS = {"baseline": BASELINE, "tuned": TUNED, "tuned_pop": TUNED_POP, "lora4_pop": LORA_POP}


def job(args):
    name, n, seed, over = args
    full = {"rounds": 200, "log_every": 200, **over, "n_people": n, "n_groups": n // GROUP, "seed": seed}
    res = run(full, threads=1)
    return {"exp": "scale", "config": name, "n": n, "seed": seed, "seconds": round(res["seconds"]), **res["logs"][-1]}


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", type=int, default=[48, 96, 192, 384, 768])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--configs", nargs="+", default=["baseline", "tuned"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    TUNED.update(json.load(open("tuned.json")))
    TUNED_POP.update({**TUNED, **TUNED_POP})
    LORA_POP.update({**TUNED, "emb_sites": "lora4", **LORA_POP})
    os.makedirs("results", exist_ok=True)
    path, ppath = "results/scale.jsonl", "results/scale_predictions.jsonl"
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    for n in args.sizes:
        for c in args.configs:                       # predict before running
            prev = [r for r in rows if r["config"] == c and r["n"] == n // 2]
            if prev and not any(r["config"] == c and r["n"] == n for r in rows):
                ex = (n - GROUP) / (n // 2 - GROUP) - 1
                pred = {"config": c, "n": n, "from_n": n // 2}
                for K in (1, 4, 12):
                    pred[f"id{K}_post"] = mean(prev, f"id{K}_post") * mean(prev, f"win_out{K}_post") ** ex
                    pred[f"win_in{K}_post"] = mean(prev, f"win_in{K}_post")
                with open(ppath, "a") as f:
                    f.write(json.dumps(pred) + "\n")
                print("PREDICT", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in pred.items()}), flush=True)
        jobs = [(c, n, s, CONFIGS[c]) for c in args.configs for s in args.seeds
                if not any(r["config"] == c and r["n"] == n and r["seed"] == s for r in rows)]
        with Pool(args.workers) as pool, open(path, "a") as f:
            for r in pool.imap_unordered(job, jobs):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print("RESULT", r["config"], "n", r["n"], "seed", r["seed"],
                      {k: round(r[k], 3) for k in ("id1_post", "id4_post", "id12_post", "dprime_post", "win_in4_post", "win_out4_post", "purity", "circles")},
                      f"({r['seconds']}s)", flush=True)
