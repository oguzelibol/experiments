"""Run the simulated circles prototype.

    python run.py                                   # full system
    python run.py --variant no_social               # ablation
    python run.py --set good_seconds=20 k_push=2    # override any Config field

Each run writes runs/<name>.json after every evaluation (status "running", then "done"),
so the dashboard can show a run while it is still training:

    python dashboard/build.py        # bakes every runs/*.json into dashboard/index.html
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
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
    ap.add_argument("--name", help="run name (default: variant plus overrides)")
    ap.add_argument("--out", help="output file (default: runs/<name>.json)")
    ap.add_argument("--note", default="", help="free-text note shown on the dashboard")
    args = ap.parse_args()
    types = {f.name: f.type for f in fields(Config)}
    over = dict(VARIANTS[args.variant])
    for kv in args.set:
        k, v = kv.split("=")
        over[k] = v.lower() == "true" if types[k] is bool else types[k](v)
    cfg = replace(Config(), **over)
    pop = Population(cfg.n_people, cfg.n_groups, cfg.vocab, seed=cfg.seed)
    name = args.name or "_".join([args.variant] + [kv.replace("=", "") for kv in args.set])
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", f"{name}.json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    t = time.time()
    record = {"name": name, "variant": args.variant, "overrides": over, "note": args.note,
              "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "status": "running", "elapsed_s": 0, "config": asdict(cfg),
              "groups": pop.groups.tolist(), "logs": []}

    def save(logs, status="running"):
        record.update(logs=logs, status=status, elapsed_s=round(time.time() - t, 1))
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(record, f, separators=(",", ":"))
        os.replace(tmp, out)

    save([])
    logs = CirclesNetwork(pop, cfg).run(Evaluator(pop), on_log=save)
    save(logs, "done")
    print(f"({time.time() - t:.0f}s) -> {out}")
