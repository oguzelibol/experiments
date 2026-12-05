"""Flatten runs/*.json into the four tables the experiment dashboard reads.

    python dashboard/export.py            # writes dashboard/data/{runs,curves,embeddings,conv_hist}.json

Each output is {"rows": [...], "meta": [...]}; meta carries this script's own text so a
reader of the dashboard can see exactly how the tables were made.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
OUT = os.path.join(HERE, "data")

# Inputs shown on the dashboard: the hyperparameters that most change the outcome.
KEY_CONFIG = ["social", "averaging", "social_loss", "good_seconds", "sharpness_seconds", "d_near",
              "d_far", "k_pull", "k_push", "anchor", "x_matches", "avg_every", "circle_threshold",
              "explore", "outer_mix", "rounds", "n_people", "n_groups", "seed"]
METRICS = ["ident", "group_ident", "circles", "purity", "ai_fidelity", "ai_group_fidelity",
           "nll_own", "nll_other", "nll_true", "d_in", "d_out", "rho", "conv_sec",
           "loss_social", "loss_lm", "loss_anchor", "frac_good", "frac_near_match"]


def kind(r):
    if not r["config"]["social"] or not r["config"]["averaging"] or r["variant"] != "full":
        return "ablation"
    return "baseline" if not r.get("overrides") or set(r["overrides"]) <= {"log_every"} else "sweep"


def main(runs_dir=RUNS, out_dir=OUT):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(runs_dir, "*.json")))]
    order = {"baseline": 0, "ablation": 1, "sweep": 2}
    runs.sort(key=lambda r: (order[kind(r)], r["config"]["seed"], r["name"]))
    run_rows, curves, emb, hist = [], [], [], []
    for r in runs:
        cfg, logs = r["config"], r["logs"]
        last = logs[-1] if logs else {}
        row = {"run": r["name"], "kind": kind(r), "note": r.get("note", ""), "status": r["status"],
               "started": r.get("started"), "elapsed_min": round(r.get("elapsed_s", 0) / 60, 1),
               "round": last.get("round", 0), "rounds": cfg["rounds"],
               "changed": " ".join(f"{k}={v}" for k, v in (r.get("overrides") or {}).items()
                                   if k != "log_every") or "-"}
        row.update({f"cfg_{k}": cfg[k] for k in KEY_CONFIG})
        row.update({m: last.get(m) for m in METRICS})
        run_rows.append(row)
        for m in logs:
            curves.append({"run": r["name"], **{k: m.get(k) for k in ["round"] + METRICS}})
            s = m["snapshot"]
            leaders = set(s["leaders"])
            for p, (x, y) in enumerate(s["xy"]):
                emb.append({"run": r["name"], "round": m["round"], "person": p,
                            "group": int(r["groups"][p]) + 1, "circle": s["circle"][p] + 1,
                            "leader": int(p in leaders), "x": x, "y": y})
            for b, c in enumerate(m["sec_hist"]):
                hist.append({"run": r["name"], "round": m["round"], "sec_from": 5 * b, "count": c})
    code = open(os.path.abspath(__file__)).read()
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in [("runs", run_rows), ("curves", curves), ("embeddings", emb), ("conv_hist", hist)]:
        meta = [{"label": "export.py", "value": code, "type": "code", "lang": "python"},
                {"label": "Input", "value": "circles/runs/*.json (written by run.py)"}]
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump({"rows": rows, "meta": meta}, f, separators=(",", ":"))
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main(*sys.argv[1:])
