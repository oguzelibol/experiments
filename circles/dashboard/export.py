"""Flatten the experiment logs into the tables the experiment dashboard reads.

    python dashboard/export.py     # writes dashboard/data/{runs,curves,embeddings,conv_hist,sweeps}.json

Inputs: runs/*.json (written live by `run.py --name ...`) and results/*.jsonl (written by
sweep.py and scale.py, one row per run with its final metrics). Each output is
{"rows": [...], "meta": [...]}; meta carries this script's own text so a reader of the
dashboard can see exactly how the tables were made.
"""
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

# Inputs shown on the dashboard: the settings that most change the outcome.
KEY_CONFIG = ["social", "averaging", "avg_scope", "circle_rank", "social_loss", "emb_sites", "emb_lr", "lr", "avg_every", "anchor",
              "history_cap", "good_seconds", "sharpness_seconds", "d_near", "d_far", "k_pull", "k_push",
              "x_matches", "local_steps", "circle_threshold", "outer_mix", "explore", "d", "rounds",
              "n_people", "n_groups", "seed"]
# Fields added to Config after some runs were made, with the value those runs used.
OLD_DEFAULTS = {"avg_scope": "circles", "circle_rank": 0}
METRICS = ["id1_post", "id4_post", "id12_post", "id4_pre", "oracle1", "oracle4", "oracle12", "pred4_post",
           "dprime_post", "eff_in_post", "win_in4_post", "win_out4_post", "nll_post", "nll_true",
           "circles", "purity", "d_in", "d_out", "d_nn", "ai_person", "ai_group", "conv_sec",
           "match_in_group", "loss_social", "loss_lm", "loss_anchor", "frac_good"]
SWEEP_METRICS = ["id1_post", "id4_post", "id12_post", "id4_pre", "pred4_post", "dprime_post", "eff_in_post",
                 "circles", "purity", "ai_person", "ai_group", "d_in", "d_out", "seconds"]


def kind(r):
    c = r["config"]
    if not c["social"] or not c["averaging"] or c["social_loss"] != "spring":
        return "ablation"
    return "seed" if c["seed"] != 0 else "main"


def setting_text(s):
    return " ".join(f"{k}={v}" for k, v in s.items() if k != "log_every") or "defaults"


def main(root=ROOT, out_dir=os.path.join(HERE, "data")):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "runs", "*.json")))]
    runs.sort(key=lambda r: ({"main": 0, "ablation": 1, "seed": 2}[kind(r)], r["name"]))
    run_rows, curves, emb, hist = [], [], [], []
    for r in runs:
        cfg, logs = r["config"], r["logs"]
        last = logs[-1] if logs else {}
        over = {k: v for k, v in (r.get("overrides") or {}).items() if k != "log_every"}
        row = {"run": r["name"], "kind": kind(r), "note": r.get("note", ""), "status": r["status"],
               "started": r.get("started"), "elapsed_min": round(r.get("seconds", 0) / 60, 1),
               "round": last.get("round", 0), "rounds": cfg["rounds"], "changed": setting_text(over)}
        row.update({f"cfg_{k}": cfg.get(k, OLD_DEFAULTS.get(k)) for k in KEY_CONFIG})
        row.update({m: last.get(m) for m in METRICS})
        run_rows.append(row)
        for m in logs:
            curves.append({"run": r["name"], **{k: m.get(k) for k in ["round"] + METRICS}})
            s = m.get("snapshot")
            if s:
                leaders = set(s["leaders"])
                for p, (x, y) in enumerate(s["xy"]):
                    emb.append({"run": r["name"], "round": m["round"], "person": p,
                                "group": int(r["groups"][p]) + 1, "circle": s["circle"][p] + 1,
                                "leader": int(p in leaders), "x": x, "y": y})
            for b, c in enumerate(m.get("sec_hist", [])):
                hist.append({"run": r["name"], "round": m["round"], "sec_from": 5 * b, "count": c})

    # Sweeps: mean over seeds of each setting of each experiment.
    groups = defaultdict(list)
    tuned = json.load(open(os.path.join(root, "tuned.json")))
    adapter = json.load(open(os.path.join(root, "tuned_adapter.json")))
    slow = {"emb_lr": 0.01, "avg_every": 1, "anchor": 1.0, "history_cap": 600}   # sweep.py's T + A
    BASES = {"refine": ("tuned", tuned), "hier": ("adapter", adapter),
             "lora": ("slow emb", slow), "lora_follow": ("slow emb", slow)}
    for p in sorted(glob.glob(os.path.join(root, "results", "*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if "exp" not in r or "id4_post" not in r:
                continue
            if r["exp"] == "scale":
                s = f"{r['config']}, {r['n']} people"
            elif r["exp"] in BASES:  # changes around a named base setting: show only the change
                label, base = BASES[r["exp"]]
                diff = {k: v for k, v in r["set"].items() if base.get(k) != v}
                s = label + (", " + setting_text(diff) if diff else "")
            else:
                s = setting_text(r.get("set", {}))
            groups[(r["exp"], s)].append(r)
    sweeps = []
    for (exp, s), rs in groups.items():
        row = {"key": f"{exp}: {s}", "experiment": exp, "setting": s, "seeds": len(rs),
               "people": rs[0].get("n", 48 if exp != "levers192" else 192)}
        row.update({k: round(sum(r[k] for r in rs) / len(rs), 4) for k in SWEEP_METRICS if all(k in r for r in rs)})
        sweeps.append(row)

    code = open(os.path.abspath(__file__)).read()
    os.makedirs(out_dir, exist_ok=True)
    tables = [("runs", run_rows, "circles/runs/*.json"), ("curves", curves, "circles/runs/*.json"),
              ("embeddings", emb, "circles/runs/*.json"), ("conv_hist", hist, "circles/runs/*.json"),
              ("sweeps", sweeps, "circles/results/*.jsonl")]
    for name, rows, src in tables:
        meta = [{"label": "export.py", "value": code, "type": "code", "lang": "python"},
                {"label": "Input", "value": src}]
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump({"rows": rows, "meta": meta}, f, separators=(",", ":"))
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
