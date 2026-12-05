"""Draw the figures in THEORY.md from results/*.jsonl."""
import glob
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 160, "savefig.bbox": "tight", "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left"})


def load(name):
    return [json.loads(l) for l in open(f"results/{name}.jsonl")]


def by_setting(rows):
    g = defaultdict(list)
    for r in rows:
        g[json.dumps(r["set"], sort_keys=True)].append(r)
    return g


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def fig_law():
    rows = [r for n in ("baseline", "capacity", "timescale", "spring", "data", "drift", "combo", "refine") for r in load(n)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, K in zip(axes, (1, 4, 12)):
        a = [r[f"id{K}_post"] for r in rows]
        p = [r[f"pred{K}_post"] for r in rows]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        ax.scatter(p, a, s=14, color=BLUE, edgecolor="white", linewidth=0.5)
        ax.set_title(f"{K} utterance{'s' if K > 1 else ''}")
        ax.set_xlabel("Accuracy predicted from separability")
        ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02)
        ax.text(0.04, 0.9, f"r = {np.corrcoef(a, p)[0, 1]:.3f}\n{len(a)} runs", transform=ax.transAxes, color=MUTED, va="top")
    axes[0].set_ylabel("Measured accuracy")
    fig.suptitle("Separability alone predicts identification accuracy", x=0.06, y=1.06, ha="left", fontweight="bold")
    fig.savefig("figures/law.png")


def fig_levers():
    base = mean(load("baseline"), "id4_post")
    cap, ts, sp, da, combo = (by_setting(load(n)) for n in ("capacity", "timescale", "spring", "data", "combo"))
    dr = by_setting(load("drift"))
    k = lambda d: json.dumps(d, sort_keys=True)
    items = [
        ("Baseline", base),
        ("Weaker hold on spring target (anchor 1)", mean(sp[k({"anchor": 1.0})], "id4_post")),
        ("Longer history (600)", mean(da[k({"emb_sites": "layers", "history_cap": 600})], "id4_post")),
        ("Bigger embedding (720 multipliers)", mean(cap[k({"d": 48, "emb_sites": "layers+gi+gh"})], "id4_post")),
        ("Average every 2 rounds", mean(ts[k({"avg_every": 2})], "id4_post")),
        ("Slow embedding + average every round", mean(dr[k({"avg_every": 1, "emb_lr": 0.01, "lr": 0.003})], "id4_post")),
        ("All of the above (tuned)", mean(combo[k({"anchor": 1.0, "avg_every": 1, "emb_lr": 0.01, "emb_sites": "layers+gi+gh", "history_cap": 600})], "id4_post")),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names, vals = zip(*items[::-1])
    cols = [AQUA if n.startswith("All") else (MUTED if n == "Baseline" else BLUE) for n in names]
    ax.barh(names, vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v - 0.012, i, f"{v:.2f}", va="center", ha="right", color="white", fontweight="bold")
    ax.axvline(0.997, color=MUTED, lw=1, ls="--")
    ax.text(1.005, len(vals) - 1, "ceiling\n0.997", ha="left", va="center", color=MUTED, fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Chance of finding the right person from 4 utterances (48 people)")
    ax.set_title("What each lever does on its own, and together")
    fig.savefig("figures/levers.png")


def fig_drift():
    dr = by_setting(load("drift"))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for lr, col in ((3e-4, AQUA), (1e-3, BLUE), (3e-3, ORANGE)):
        xs, ys = [], []
        for a in (1, 2, 5, 10):
            rs = dr[json.dumps({"avg_every": a, "emb_lr": 0.01, "lr": lr}, sort_keys=True)]
            xs.append(lr * a), ys.append(mean(rs, "id4_post"))
        ax.plot(xs, ys, marker="o", ms=6, lw=2, color=col, markeredgecolor="white", label=f"weight learning rate {lr:g}")
    ax.set_xscale("log")
    ax.set_xlabel("Drift: weight learning rate x rounds between averaging")
    ax.set_ylabel("Accuracy, 4 utterances")
    ax.set_ylim(0.6, 0.9)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("Accuracy holds while drift is small, then falls")
    fig.savefig("figures/drift.png")


def fig_scale():
    rows = load("scale")
    preds = [json.loads(l) for l in open("results/scale_predictions.jsonl")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, K in zip(axes, (4, 12)):
        for cfg, col in (("baseline", ORANGE), ("tuned", BLUE)):
            ns = sorted({r["n"] for r in rows if r["config"] == cfg})
            ys = [mean([r for r in rows if r["config"] == cfg and r["n"] == n], f"id{K}_post") for n in ns]
            ax.plot(ns, ys, marker="o", ms=6, lw=2, color=col, markeredgecolor="white", label=f"{cfg}, measured")
            ax.text(ns[-1] * 1.07, ys[-1], cfg, color=INK, va="center", fontsize=9)
            pn = [p["n"] for p in preds if p["config"] == cfg]
            py = [p[f"id{K}_post"] for p in preds if p["config"] == cfg]
            ax.scatter(pn, py, marker="x", s=42, color=col, linewidths=1.6, label=f"{cfg}, predicted from half the size", zorder=3)
        ora = [mean([r for r in rows if r["n"] == n], f"oracle{K}") for n in ns]
        ax.plot(ns, ora, color=MUTED, lw=1, ls="--", label="ceiling (true styles)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns), ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlim(40, ns[-1] * 1.5)
        ax.set_xlabel("People")
        ax.set_title(f"{K} utterances")
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("Chance of finding the right person")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Accuracy as the population grows", x=0.06, y=1.06, ha="left", fontweight="bold")
    fig.savefig("figures/scale.png")


def fig_adapter():
    """What the embedding is (multipliers or a LoRA adapter), and how often weights are averaged."""
    k = lambda d: json.dumps(d, sort_keys=True)
    TA = {"emb_lr": 0.01, "avg_every": 1, "anchor": 1.0, "history_cap": 600}
    combo, lo, fo, dr = (by_setting(load(n)) for n in ("combo", "lora", "lora_follow", "drift"))
    ceil = {r["n_utt"]: r for r in json.load(open("results/data_ceiling.json")) if r["prior"] == "group"}
    items = [("144 multipliers", combo[k(TA)]), ("720 multipliers (tuned)", combo[k({**TA, "emb_sites": "layers+gi+gh"})])]
    items += [(f"Adapter, rank {r} ({640 * r:,} values)", lo[k({**TA, "emb_sites": f"lora{r}"})]) for r in (1, 2, 4, 8, 16)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    names = [n for n, _ in items][::-1]
    vals = [mean(rs, "id1_post") for _, rs in items][::-1]
    ax.barh(names, vals, color=[ORANGE if n.startswith("Adapter") else BLUE for n in names], height=0.62)
    for i, v in enumerate(vals):
        ax.text(v - 0.008, i, f"{v:.2f}", va="center", ha="right", color="white", fontweight="bold")
    oracle = mean(lo[k({**TA, "emb_sites": "lora4"})], "oracle1")
    for x, label in ((ceil[600]["id1"], "best possible from\n600 utterances"), (oracle, "true styles")):
        ax.axvline(x, color=MUTED, lw=1, ls="--")
    ax.text(ceil[600]["id1"] - 0.006, len(vals) - 0.42, f"best from 600\nutterances {ceil[600]['id1']:.2f}", ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.text(oracle + 0.006, len(vals) - 0.42, f"true styles\n{oracle:.2f}", ha="left", va="bottom", color=MUTED, fontsize=8)
    ax.set_xlim(0, 0.86), ax.set_ylim(-0.6, len(vals) + 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Chance of finding the right person from 1 utterance (48 people)")
    ax.set_title("An adapter as the embedding beats multipliers at every rank")
    ax = axes[1]
    mult = [(a, mean(dr[k({"avg_every": a, "emb_lr": 0.01, "lr": 0.003})], "id4_post")) for a in (1, 2, 5, 10)]
    adap = [(1, mean(lo[k({**TA, "emb_sites": "lora4"})], "id4_post"))]
    adap += [(a, mean(fo[k({**TA, "emb_sites": "lora4", "avg_every": a})], "id4_post")) for a in (10, 50)]
    for pts, col, name in ((mult, BLUE, "144 multipliers"), (adap, ORANGE, "Adapter, rank 4")):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, marker="o", ms=6, lw=2, color=col, markeredgecolor="white")
        ax.text(xs[-1] * 1.12, ys[-1], name, color=INK, va="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 50]), ax.set_xticklabels(["1", "2", "5", "10", "50"])
    ax.minorticks_off()
    ax.set_xlim(0.85, 200), ax.set_ylim(0.6, 1.0)
    ax.set_xlabel("Rounds between averaging steps")
    ax.set_ylabel("Accuracy, 4 utterances")
    ax.set_title("The adapter tolerates rare averaging")
    fig.savefig("figures/adapter.png")


def fig_scale_adapter():
    rows = load("scale")
    preds = [json.loads(l) for l in open("results/scale_predictions.jsonl")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    series = (("tuned", BLUE, "multipliers, circle averaging"), ("tuned_pop", AQUA, "multipliers, one shared network"),
              ("lora4_pop", ORANGE, "adapter, one shared network"))
    for ax, K in zip(axes, (1, 4)):
        for cfg, col, name in series:
            ns = sorted({r["n"] for r in rows if r["config"] == cfg})
            ys = [mean([r for r in rows if r["config"] == cfg and r["n"] == n], f"id{K}_post") for n in ns]
            ax.plot(ns, ys, marker="o", ms=6, lw=2, color=col, markeredgecolor="white", label=name)
            pn = [p["n"] for p in preds if p["config"] == cfg]
            ax.scatter(pn, [p[f"id{K}_post"] for p in preds if p["config"] == cfg], marker="x", s=42, color=col, linewidths=1.6, zorder=3)
        ns = sorted({r["n"] for r in rows if r["config"] == "lora4_pop"})
        ora = [mean([r for r in rows if r["n"] == n and r["config"] == "lora4_pop"], f"oracle{K}") for n in ns]
        ax.plot(ns, ora, color=MUTED, lw=1, ls="--", label="ceiling (true styles)")
        ax.scatter([], [], marker="x", s=42, color=MUTED, linewidths=1.6, label="predicted from half the size")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns), ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("People")
        ax.set_title(f"{K} utterance{'s' if K > 1 else ''}")
        ax.set_ylim((0.4, 0.8) if K == 1 else (0.85, 1.005))
    axes[0].set_ylabel("Chance of finding the right person")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("The adapter keeps its lead as the population grows", x=0.06, y=1.06, ha="left", fontweight="bold")
    fig.savefig("figures/scale_adapter.png")


def fig_grid():
    """Population size x circle size x utterances (grid.py)."""
    rows = load("grid")
    preds = {(p["n"], p["size"]): p for p in map(json.loads, open("results/grid_predictions.jsonl"))}
    base = [r for r in rows if r["setup"] == "4+0"]
    sizes = sorted({r["size"] for r in base})
    ns = sorted({r["n"] for r in base})
    shades = dict(zip(ns, (0.35, 0.55, 0.78, 1.0)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    ax = axes[0]
    for n in ns:
        ss = [s for s in sizes if any(r["n"] == n and r["size"] == s for r in base)]
        ys = [mean([r for r in base if r["n"] == n and r["size"] == s], "id1_post") for s in ss]
        ax.plot(ss, ys, marker="o", ms=6, lw=2, color=BLUE, alpha=shades[n], markeredgecolor="white", label=f"{n} people")
        ax.scatter(ss, [preds[(n, s)]["id1_post"] for s in ss], marker="x", s=42, color=INK, linewidths=1.2, zorder=3,
                   label="predicted beforehand" if n == ns[-1] else None)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes), ax.set_xticklabels([str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_ylim(0.3, 0.85)
    ax.set_xlabel("People per circle")
    ax.set_ylabel("Right person from 1 utterance")
    ax.set_title("Circle size sets accuracy, population does not")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    Ks = (1, 2, 4, 8, 16)
    for s, a in zip(sizes, (0.35, 0.55, 0.78, 1.0)):
        rs = [r for r in base if r["size"] == s]
        ys = [mean(rs, f"id{K}_post") for K in Ks]
        ax.plot(Ks, ys, marker="o", ms=6, lw=2, color=BLUE, alpha=a, markeredgecolor="white")
        ax.text(0.93, ys[0], f"circles of {s}", color=INK, va="center", ha="right", fontsize=8)
    ax.axhline(0.99, color=MUTED, lw=1, ls="--")
    ax.text(16, 0.975, "99%", color=MUTED, ha="right", va="top", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ks), ax.set_xticklabels([str(K) for K in Ks])
    ax.minorticks_off()
    ax.set_xlim(0.45, 18), ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Utterances heard")
    ax.set_title("Eight utterances are enough everywhere")
    ax = axes[2]
    for K, col in ((4, BLUE), (1, ORANGE)):
        for s, a in zip(sizes, (0.35, 0.55, 0.78, 1.0)):
            rs = [r for r in base if r["size"] == s]
            xs = [float(np.mean([r["curve"][i]["utt_seen"] for r in rs])) for i in range(4)]
            ys = [float(np.mean([r["curve"][i][f"id{K}_post"] for r in rs])) for i in range(4)]
            ax.plot(xs, ys, marker="o", ms=5, lw=2, color=col, alpha=a, markeredgecolor="white")
        ax.text(xs[-1] + 15, ys[-1], f"{K} utterance{'s' if K > 1 else ''}\nheard", color=INK, va="center", fontsize=8)
    ax.set_xlim(100, 1050), ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("Utterances each person has said so far (lighter lines: smaller circles, 6 to 48)")
    ax.set_title("How much speech before a person can be found")
    fig.savefig("figures/grid.png")


if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)
    fig_law(), fig_levers(), fig_drift()
    if glob.glob("results/scale_predictions.jsonl"):
        fig_scale()
    if glob.glob("results/lora_follow.jsonl"):
        fig_adapter()
    if any(json.loads(l)["config"] == "lora4_pop" for l in open("results/scale.jsonl")):
        fig_scale_adapter()
    if glob.glob("results/grid.jsonl"):
        fig_grid()
