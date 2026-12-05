"""Run the simulated circles prototype.

    python run.py                                   # full system
    python run.py --tuned                           # tuned settings (see THEORY.md)
    python run.py --adapter                         # LoRA adapter as the embedding, one shared network
    python run.py --variant no_social               # ablation
    python run.py --set good_seconds=20 k_push=2    # override any Config field
    python run.py --tuned --name tuned --note "tuned settings" --set log_every=10

With --name, the run is written to runs/<name>.json after every evaluation (status "running",
then "done"), with training signals and embedding snapshots, for the experiment dashboard:

    python dashboard/export.py      # -> dashboard/data/*.json, the tables the dashboard reads
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone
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


def run(overrides, verbose=False, threads=1, live_path=None, name=None, note="", eval_kw=None):
    """live_path: also write the run, with training signals and embedding snapshots, to this
    JSON file after every evaluation. eval_kw: Evaluator options, e.g. {"Ks": (1, 2, 4), "n_utt": 48}."""
    torch.set_num_threads(threads)
    cfg = make_config(overrides)
    pop = Population(cfg.n_people, cfg.n_groups, cfg.vocab, seed=cfg.seed)
    t = time.time()
    record = {"name": name, "note": note, "overrides": overrides, "config": asdict(cfg),
              "groups": pop.groups.tolist(), "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "status": "running", "seconds": 0, "logs": []}

    def save(logs, status="running"):
        if not live_path:
            return
        record.update(logs=logs, status=status, seconds=round(time.time() - t, 1))
        os.makedirs(os.path.dirname(live_path) or ".", exist_ok=True)
        with open(live_path + ".tmp", "w") as f:
            json.dump(record, f, separators=(",", ":"))
        os.replace(live_path + ".tmp", live_path)

    save([])
    logs = CirclesNetwork(pop, cfg).run(Evaluator(pop, **(eval_kw or {})), verbose=verbose, on_log=save, detail=bool(live_path))
    save(logs, "done")
    return {"config": asdict(cfg), "overrides": overrides, "logs": logs, "seconds": time.time() - t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="full")
    ap.add_argument("--tuned", action="store_true", help="start from the tuned settings in tuned.json")
    ap.add_argument("--adapter", action="store_true", help="start from tuned_adapter.json: adapter embedding, one shared network")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None, help="final result file (default results.json, or none with --name)")
    ap.add_argument("--name", help="write the run live to runs/<name>.json for the dashboard")
    ap.add_argument("--note", default="", help="free-text note shown on the dashboard")
    args = ap.parse_args()
    over = dict(VARIANTS[args.variant])
    for flag, name in ((args.tuned, "tuned.json"), (args.adapter, "tuned_adapter.json")):
        if flag:
            over.update(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))))
    over.update(kv.split("=") for kv in args.set)
    live = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", f"{args.name}.json") if args.name else None
    res = run(over, verbose=True, threads=args.threads, live_path=live, name=args.name, note=args.note)
    print(f"({res['seconds']:.0f}s)" + (f" -> {live}" if live else ""))
    out = args.out or (None if args.name else "results.json")
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)
