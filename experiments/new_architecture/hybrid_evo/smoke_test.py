"""Quick check: hybrid vs. plain backprop on byte-level text, same token stream.

Standalone (does not need the evaluator). Usage, from experiments/new_architecture:
    python -m hybrid_evo.smoke_test --data path/to/text.txt --steps 300
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .baseline import BackpropBaseline
from .learner import HybridEvoLearner


def batches(data: np.ndarray, B: int, T: int, rng: np.random.Generator):
    while True:
        ix = rng.integers(0, len(data) - T - 1, B)
        chunk = torch.from_numpy(np.stack([data[i : i + T + 1] for i in ix]).astype(np.int64))
        yield chunk[:, :-1], chunk[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--B", type=int, default=16)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--pop", type=int, default=6)
    ap.add_argument("--gen_steps", type=int, default=25)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    raw = np.frombuffer(open(a.data, "rb").read(), dtype=np.uint8)
    split = int(0.9 * len(raw))
    train, val = raw[:split], raw[split:]
    vx, vy = next(batches(val, 64, a.T, np.random.default_rng(123)))

    learners = {
        "backprop": BackpropBaseline(seed=a.seed),
        "hybrid": HybridEvoLearner(pop_size=a.pop, gen_steps=a.gen_steps, seed=a.seed),
    }
    results = {}
    for name, L in learners.items():
        stream = batches(train, a.B, a.T, np.random.default_rng(a.seed))  # identical stream per learner
        t0, curve = time.time(), []
        for s in range(1, a.steps + 1):
            x, y = next(stream)
            st = L.train_step(x, y)
            if s % a.eval_every == 0 or s == a.steps:
                vl = L.eval_loss(vx, vy)
                curve.append((s * a.B * a.T, round(vl, 4)))
                extra = f" best={st.get('best_genome')}" if "best_genome" in st else ""
                print(f"[{name}] step {s} tokens {s*a.B*a.T} val {vl:.4f} ({time.time()-t0:.0f}s){extra}", flush=True)
        results[name] = {"curve": curve, "params": L.num_params(), "compute_tokens": st["forward_tokens"]}
        if name == "hybrid":
            for g in L.log:
                print("  gen", g["step"], g["elite_fitness"], g["mutations"])
    print(json.dumps(results))


if __name__ == "__main__":
    main()
