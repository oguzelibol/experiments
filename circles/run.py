"""Run the simulated circles prototype.

    python run.py                                   # full system
    python run.py --variant no_social               # ablation
    python run.py --set good_seconds=20 k_push=2    # override any Config field
"""
import argparse
import json
import time
from dataclasses import replace, asdict, fields

from personas import Population
from network import Config, CirclesNetwork
from evaluate import Evaluator

VARIANTS = {
    "full": {},
    "no_social": {"social": False},
    "no_averaging": {"averaging": False},
    "contrastive": {"social_loss": "contrastive"},
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="full")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    types = {f.name: f.type for f in fields(Config)}
    over = dict(VARIANTS[args.variant])
    for kv in args.set:
        k, v = kv.split("=")
        over[k] = v.lower() == "true" if types[k] is bool else types[k](v)
    cfg = replace(Config(), **over)
    pop = Population(cfg.n_people, cfg.n_groups, cfg.vocab, seed=cfg.seed)
    t = time.time()
    logs = CirclesNetwork(pop, cfg).run(Evaluator(pop))
    print(f"({time.time() - t:.0f}s)")
    with open(args.out, "w") as f:
        json.dump({"variant": args.variant, "config": asdict(cfg), "logs": logs}, f, indent=1)
