"""Run the simulated circles prototype.

    python run.py                                   # full system
    python run.py --tuned                           # tuned settings (see THEORY.md)
    python run.py --variant no_social               # ablation
    python run.py --set good_seconds=20 k_push=2    # override any Config field
"""
import argparse
import json
import os
import time
from dataclasses import replace, asdict, fields

import torch

from personas import Population
from network import Config, CirclesNetwork
from evaluate import Evaluator

VARIANTS = {
    "full": {},
    "no_social": {"social": False},
    "no_averaging": {"averaging": False},
    "contrastive": {"social_loss": "contrastive"},
}


def make_config(overrides):
    types = {f.name: f.type for f in fields(Config)}
    out = {}
    for k, v in overrides.items():
        if isinstance(v, str):
            v = v.lower() == "true" if types[k] is bool else types[k](v)
        out[k] = v
    return replace(Config(), **out)


def run(overrides, verbose=False, threads=1):
    torch.set_num_threads(threads)
    cfg = make_config(overrides)
    pop = Population(cfg.n_people, cfg.n_groups, cfg.vocab, seed=cfg.seed)
    t = time.time()
    logs = CirclesNetwork(pop, cfg).run(Evaluator(pop), verbose=verbose)
    return {"config": asdict(cfg), "overrides": overrides, "logs": logs, "seconds": time.time() - t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="full")
    ap.add_argument("--tuned", action="store_true", help="start from the tuned settings in tuned.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    over = dict(VARIANTS[args.variant])
    if args.tuned:
        over.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned.json"))))
    over.update(kv.split("=") for kv in args.set)
    res = run(over, verbose=True, threads=args.threads)
    print(f"({res['seconds']:.0f}s)")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
