"""Sample-efficiency metrics computed from learning curves.

A curve is two aligned sequences: tokens seen (increasing) and validation
loss in bits per byte at that point. Lower bpb is better.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np


def tokens_to_target(tokens: Sequence[float], bpb: Sequence[float], target: float) -> Optional[float]:
    """Tokens needed to first reach `target` bpb, interpolated linearly in
    log(tokens) between the two bracketing evaluations. None if never reached."""
    t, l = np.asarray(tokens, float), np.asarray(bpb, float)
    hit = np.nonzero(l <= target)[0]
    if len(hit) == 0:
        return None
    i = hit[0]
    if i == 0:
        return float(t[0])
    t0, t1, l0, l1 = t[i - 1], t[i], l[i - 1], l[i]
    frac = (l0 - target) / (l0 - l1) if l0 != l1 else 1.0
    if t0 <= 0:  # step-0 point: interpolate linearly
        return float(t0 + frac * (t1 - t0))
    return float(math.exp(math.log(t0) + frac * (math.log(t1) - math.log(t0))))


def aulc(tokens: Sequence[float], bpb: Sequence[float], t_min: float, t_max: float, n: int = 200) -> float:
    """Normalized area under the learning curve in log-token space: the mean
    bpb over log-uniform token counts in [t_min, t_max]. Lower is better.
    Weighs early learning (small data) as much as late learning."""
    t, l = np.asarray(tokens, float), np.asarray(bpb, float)
    m = t > 0
    grid = np.linspace(math.log(t_min), math.log(t_max), n)
    return float(np.interp(grid, np.log(t[m]), l[m]).mean())


def fit_power_law(tokens: Sequence[float], bpb: Sequence[float], min_tokens: float = 0.0):
    """Fit bpb(D) = E + A * D^-alpha by grid search over E and least squares
    in log space. Returns dict(E, A, alpha, rmse) or None if too few points."""
    t, l = np.asarray(tokens, float), np.asarray(bpb, float)
    m = t > max(min_tokens, 0)
    t, l = t[m], l[m]
    if len(t) < 4:
        return None
    lt = np.log(t)
    best = None
    for E in np.linspace(0.0, l.min() * 0.995, 400):
        y = np.log(l - E)
        slope, icpt = np.polyfit(lt, y, 1)
        pred = E + np.exp(icpt + slope * lt)
        rmse = float(np.sqrt(np.mean((pred - l) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"E": float(E), "A": float(math.exp(icpt)), "alpha": float(-slope), "rmse": rmse}
    return best


def power_law_tokens_for(fit: dict, target: float) -> Optional[float]:
    """Invert a power-law fit: tokens needed to reach `target` bpb."""
    if fit is None or fit["alpha"] <= 0 or target <= fit["E"]:
        return None
    return float(((target - fit["E"]) / fit["A"]) ** (-1.0 / fit["alpha"]))


def data_multipliers(model_curve: dict, base_curve: dict, targets: Sequence[float]) -> dict:
    """For each target bpb reached by both: baseline_tokens / model_tokens.
    >1 means the model needs fewer tokens than the baseline."""
    out = {}
    for tgt in targets:
        a = tokens_to_target(model_curve["tokens"], model_curve["bpb"], tgt)
        b = tokens_to_target(base_curve["tokens"], base_curve["bpb"], tgt)
        out[f"{tgt:g}"] = (b / a) if (a and b) else None
    return out


def effective_data_multiplier(model_curve: dict, base_curve: dict, at_tokens: Optional[float] = None) -> dict:
    """How many tokens the baseline needs to match the model's loss at
    `at_tokens` (default: the model's last point), divided by `at_tokens`.
    Uses the baseline's measured curve if it gets there, otherwise
    extrapolates with a power-law fit to the baseline and says so."""
    mt, ml = np.asarray(model_curve["tokens"], float), np.asarray(model_curve["bpb"], float)
    if at_tokens is None:
        at_tokens = float(mt[-1])
    m = mt > 0
    level = float(np.interp(math.log(at_tokens), np.log(mt[m]), ml[m]))
    b = tokens_to_target(base_curve["tokens"], base_curve["bpb"], level)
    extrapolated = False
    if b is None:
        fit = fit_power_law(base_curve["tokens"], base_curve["bpb"],
                            min_tokens=0.01 * max(base_curve["tokens"]))
        b = power_law_tokens_for(fit, level)
        extrapolated = True
    return {"at_tokens": at_tokens, "model_bpb": level,
            "baseline_tokens_needed": b,
            "multiplier": (b / at_tokens) if b else None,
            "extrapolated": extrapolated}


def summarize_curve(tokens, bpb, targets, t_min, t_max) -> dict:
    return {
        "final_bpb": float(bpb[-1]),
        "best_bpb": float(min(bpb)),
        "aulc_bpb": aulc(tokens, bpb, t_min, t_max),
        "tokens_to_target": {f"{t:g}": tokens_to_target(tokens, bpb, t) for t in targets},
        "power_law": fit_power_law(tokens, bpb, min_tokens=0.01 * t_max),
    }
