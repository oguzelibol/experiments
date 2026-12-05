"""Run a learner through a fixed data budget and measure sample efficiency."""
from __future__ import annotations

import json
import math
import time
from typing import Optional, Sequence

import numpy as np
import torch

from . import metrics as M
from .data import VOCAB_SIZE, TokenStream, load_corpus, split_corpus, val_batches
from .learner import LearnerFactory, RunContext

DEFAULT_TARGETS = (4.0, 3.5, 3.0, 2.75, 2.5, 2.25, 2.0, 1.75, 1.5, 1.25)
LN2 = math.log(2)


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def eval_steps(total_steps: int, n_evals: int) -> list[int]:
    """Step 0 plus ~n_evals log-spaced steps ending exactly at total_steps."""
    s = np.unique(np.round(np.geomspace(1, total_steps, n_evals)).astype(int))
    return [0] + [int(x) for x in s]


def _val_bpb(learner, vb) -> float:
    tot, n = 0.0, 0
    for x, y in vb:
        tot += learner.eval_loss(x, y) * x.numel()
        n += x.numel()
    return tot / n / LN2


def evaluate(make_learner: LearnerFactory, *, name: str = "model",
             corpus: str = "tinyshakespeare", budget_tokens: int = 2_000_000,
             seeds: Sequence[int] = (0, 1, 2), batch_size: int = 16, seq_len: int = 128,
             n_evals: int = 16, val_windows: int = 256, eval_batch_size: int = 64,
             unique_limit: Optional[int] = None, targets: Sequence[float] = DEFAULT_TARGETS,
             device: Optional[str] = None, out_path: Optional[str] = None,
             verbose: bool = True) -> dict:
    """Train one learner per seed on the same data budget and record the
    validation learning curve (bits per byte vs training tokens seen).

    Returns a JSON-serialisable dict with the config, per-seed curves and
    metrics, the mean curve, and summary metrics. If `out_path` is given the
    dict is also written there.
    """
    device = device or default_device()
    data = load_corpus(corpus)
    split = split_corpus(data, corpus)
    vb = val_batches(split.val, seq_len, val_windows, eval_batch_size, device)
    tokens_per_step = batch_size * seq_len
    total_steps = math.ceil(budget_tokens / tokens_per_step)
    steps = eval_steps(total_steps, n_evals)
    t_min, t_max = steps[1] * tokens_per_step, total_steps * tokens_per_step

    config = dict(name=name, corpus=corpus, train_bytes=int(len(split.train)), val_bytes=int(len(split.val)),
                  budget_tokens=t_max, batch_size=batch_size, seq_len=seq_len, total_steps=total_steps,
                  eval_steps=steps, val_windows=sum(x.size(0) for x, _ in vb),
                  unique_limit=unique_limit, targets=list(targets), seeds=list(seeds), device=device)
    if verbose:
        print(f"[eval] {name}: {t_max:,} tokens, {total_steps} steps x {tokens_per_step} tokens, "
              f"seeds={list(seeds)}, device={device}")

    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        ctx = RunContext(seed=seed, vocab_size=VOCAB_SIZE, seq_len=seq_len, batch_size=batch_size,
                         budget_tokens=t_max, device=device)
        learner = make_learner(ctx)
        stream = TokenStream(split.train, batch_size, seq_len, seed, unique_limit, device)
        curve = {"tokens": [], "unique_tokens": [], "bpb": [], "train_loss": [], "wall_s": []}
        fwd, last_train, t0, step = 0, float("nan"), time.time(), 0
        for target_step in steps:
            while step < target_step:
                stats = learner.train_step(*stream.next_batch()) or {}
                fwd += int(stats.get("forward_tokens", 0))
                last_train = float(stats.get("loss", float("nan")))
                step += 1
            bpb = _val_bpb(learner, vb)
            curve["tokens"].append(stream.tokens_seen)
            curve["unique_tokens"].append(stream.unique_tokens)
            curve["bpb"].append(bpb)
            curve["train_loss"].append(last_train)
            curve["wall_s"].append(time.time() - t0)
            if verbose:
                print(f"  seed {seed} step {step:>6} tokens {stream.tokens_seen:>11,} val {bpb:.4f} bpb "
                      f"({time.time() - t0:.0f}s)")
        n_params = learner.num_params() if hasattr(learner, "num_params") else None
        runs.append({"seed": seed, "curve": curve, "num_params": n_params,
                     "forward_tokens": fwd or None, "epochs": stream.epoch,
                     "metrics": M.summarize_curve(curve["tokens"], curve["bpb"], targets, t_min, t_max)})

    tokens = runs[0]["curve"]["tokens"]
    all_bpb = np.array([r["curve"]["bpb"] for r in runs])
    mean_curve = {"tokens": tokens, "bpb": all_bpb.mean(0).tolist(), "bpb_std": all_bpb.std(0).tolist()}

    def ms(key):
        v = [r["metrics"][key] for r in runs]
        return {"mean": float(np.mean(v)), "std": float(np.std(v))}

    summary = M.summarize_curve(tokens, mean_curve["bpb"], targets, t_min, t_max)
    summary.update({"final_bpb_seeds": ms("final_bpb"), "aulc_bpb_seeds": ms("aulc_bpb"),
                    "num_params": runs[0]["num_params"],
                    "wall_s_mean": float(np.mean([r["curve"]["wall_s"][-1] for r in runs]))})
    result = {"config": config, "summary": summary, "mean_curve": mean_curve, "runs": runs}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(result, f, indent=1)
        if verbose:
            print(f"[eval] wrote {out_path}")
    return result


_MUST_MATCH = ("corpus", "batch_size", "seq_len", "val_windows", "unique_limit")


def compare(model: dict, baseline: dict, targets: Optional[Sequence[float]] = None) -> dict:
    """Sample-efficiency comparison of a model result against a baseline result
    (both from `evaluate`). Returns data multipliers (>1: model needs fewer
    tokens) and the difference in AULC."""
    for k in _MUST_MATCH:
        if model["config"][k] != baseline["config"][k]:
            raise ValueError(f"configs differ on {k}: {model['config'][k]} vs {baseline['config'][k]}")
    targets = targets or model["config"]["targets"]
    mc, bc = model["mean_curve"], baseline["mean_curve"]
    t_min = max(mc["tokens"][1], bc["tokens"][1])
    t_max = min(mc["tokens"][-1], bc["tokens"][-1])
    mult = M.data_multipliers(mc, bc, targets)
    vals = [v for v in mult.values() if v]
    return {
        "model": model["config"]["name"], "baseline": baseline["config"]["name"],
        "data_multiplier_at_target": mult,
        "data_multiplier_geomean": float(np.exp(np.mean(np.log(vals)))) if vals else None,
        "effective_data_multiplier_at_budget": M.effective_data_multiplier(mc, bc),
        "aulc_bpb": {"model": M.aulc(mc["tokens"], mc["bpb"], t_min, t_max),
                     "baseline": M.aulc(bc["tokens"], bc["bpb"], t_min, t_max)},
        "final_bpb": {"model": mc["bpb"][-1], "baseline": bc["bpb"][-1]},
    }


def format_report(result: dict, comparison: Optional[dict] = None) -> str:
    s, c = result["summary"], result["config"]
    lines = [f"== {c['name']} on {c['corpus']} ({c['budget_tokens']:,} tokens, {len(c['seeds'])} seeds) ==",
             f"params: {s['num_params']}",
             f"final bpb: {s['final_bpb_seeds']['mean']:.4f} ± {s['final_bpb_seeds']['std']:.4f}",
             f"AULC (mean bpb over log-tokens): {s['aulc_bpb_seeds']['mean']:.4f} ± {s['aulc_bpb_seeds']['std']:.4f}",
             "tokens to reach target bpb:"]
    for k, v in s["tokens_to_target"].items():
        lines.append(f"  {k:>6}: {v:,.0f}" if v else f"  {k:>6}: not reached")
    pl = s.get("power_law")
    if pl:
        lines.append(f"power law fit: bpb ≈ {pl['E']:.3f} + {pl['A']:.3g}·D^-{pl['alpha']:.3f}")
    if comparison:
        lines.append(f"-- vs {comparison['baseline']} --")
        for k, v in comparison["data_multiplier_at_target"].items():
            if v:
                lines.append(f"  data multiplier at {k} bpb: {v:.2f}x")
        g = comparison["data_multiplier_geomean"]
        lines.append(f"  geomean data multiplier: {g:.2f}x" if g else "  geomean data multiplier: n/a")
        e = comparison["effective_data_multiplier_at_budget"]
        if e["multiplier"]:
            lines.append(f"  effective data multiplier at budget: {e['multiplier']:.2f}x"
                         + (" (extrapolated)" if e["extrapolated"] else ""))
        a = comparison["aulc_bpb"]
        lines.append(f"  AULC: model {a['model']:.4f} vs baseline {a['baseline']:.4f}")
    return "\n".join(lines)


def plot_curves(results: Sequence[dict], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in results:
        mc = r["mean_curve"]
        t, b, sd = np.array(mc["tokens"][1:]), np.array(mc["bpb"][1:]), np.array(mc["bpb_std"][1:])
        ax.plot(t, b, marker="o", ms=3, label=r["config"]["name"])
        ax.fill_between(t, b - sd, b + sd, alpha=0.2)
    ax.set_xscale("log")
    ax.set_xlabel("training tokens seen (bytes)")
    ax.set_ylabel("validation bits per byte")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
