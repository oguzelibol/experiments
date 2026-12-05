"""Summarise results/grid.jsonl against results/grid_predictions.jsonl (PREDICTIONS.md, P7)."""
import collections
import json

import numpy as np

rows = [json.loads(l) for l in open("results/grid.jsonl")]
preds = {(p["n"], p["size"]): p for p in map(json.loads, open("results/grid_predictions.jsonl"))}
Ks = (1, 2, 4, 8, 16)
g = collections.defaultdict(list)
for r in rows:
    g[(r["size"], r["n"], r["setup"])].append(r)
m = lambda rs, k: float(np.mean([r[k] for r in rs]))

print("circle size, people, setup: accuracy on 1/2/4/8/16 utterances | predicted 1/4 | d' | win_out4 | circles found (groups)")
for (s, n, su), rs in sorted(g.items()):
    p = preds[(n, s)]
    print(f"{s:3d} {n:4d} {su} | " + " ".join(f"{m(rs, f'id{K}_post'):.3f}" for K in Ks) + f" | {p['id1_post']:.3f} {p['id4_post']:.3f} | {m(rs, 'dprime_post'):.2f} | "
          f"{m(rs, 'win_out4_post'):.3f} | {[r['circles'] for r in rs]} ({n // s})")

base = {k: v for k, v in g.items() if k[2] == "4+0"}
print("\nH7a spread across population sizes at fixed circle size (4+0):")
for s in sorted({k[0] for k in base}):
    for K in (1, 4):
        v = [m(rs, f"id{K}_post") for (s2, n, _), rs in sorted(base.items()) if s2 == s]
        print(f"  circles of {s}, {K} utt: " + " ".join(f"{x:.3f}" for x in v) + f"  range {max(v) - min(v):.3f}")
print("\nH7b error against prediction (measured - predicted), 4+0:")
for K in (1, 2, 4, 8):
    e = [m(rs, f"id{K}_post") - preds[(n, s)][f"id{K}_post"] for (s, n, _), rs in base.items()]
    print(f"  {K} utt: mean {np.mean(e):+.3f}, mean abs {np.mean(np.abs(e)):.3f}, max abs {np.max(np.abs(e)):.3f}")
print("\nH7c by circle size, mean over population sizes (4+0):")
for s in sorted({k[0] for k in base}):
    rs = [r for (s2, n, _), v in base.items() if s2 == s for r in v]
    print(f"  circles of {s}: " + " ".join(f"{K}: {m(rs, f'id{K}_post'):.3f}" for K in Ks) + f" | true styles 1 utt {m(rs, 'oracle1'):.3f}")
print("\nH7d accuracy as people say more (4+0), by circle size: utterances said, 1 utt, 4 utt")
for s in sorted({k[0] for k in base}):
    rs = [r for (s2, n, _), v in base.items() if s2 == s for r in v]
    print(f"  circles of {s}: " + " | ".join(f"{np.mean([r['curve'][i]['utt_seen'] for r in rs]):.0f}: {np.mean([r['curve'][i]['id1_post'] for r in rs]):.3f} {np.mean([r['curve'][i]['id4_post'] for r in rs]):.3f}" for i in range(4)))
print("\nH7e three-level minus all-personal, paired by cell and seed:")
for key in ("id1_post", "id4_post", "dprime_post"):
    d = []
    for (s, n, su), rs in g.items():
        if su == "4+4":
            a = {r["seed"]: r for r in rs}
            b = {r["seed"]: r for r in g[(s, n, "4+0")]}
            d += [a[k][key] - b[k][key] for k in a]
    print(f"  {key}: {np.mean(d):+.4f} +- {np.std(d, ddof=1) / np.sqrt(len(d)):.4f} (n={len(d)})")
for i in range(4):
    d = []
    for (s, n, su), rs in g.items():
        if su == "4+4":
            a = {r["seed"]: r for r in rs}
            b = {r["seed"]: r for r in g[(s, n, "4+0")]}
            d += [a[k]["curve"][i]["id1_post"] - b[k]["curve"][i]["id1_post"] for k in a]
    print(f"  round {50 * (i + 1)}, 1 utt: {np.mean(d):+.4f} +- {np.std(d, ddof=1) / np.sqrt(len(d)):.4f}")
by_size = collections.defaultdict(list)
for (s, n, su), rs in g.items():
    if su == "4+4":
        a = {r["seed"]: r for r in rs}
        b = {r["seed"]: r for r in g[(s, n, "4+0")]}
        by_size[s] += [a[k]["id1_post"] - b[k]["id1_post"] for k in a]
print("  by circle size, 1 utt: " + ", ".join(f"{s}: {np.mean(v):+.3f}" for s, v in sorted(by_size.items())))
print("\nH7f circles found / hidden groups, purity (all runs): ",
      f"max relative error {max(abs(r['circles'] - r['groups']) / r['groups'] for r in rows):.3f}, min purity {min(r['purity'] for r in rows):.3f}, "
      f"exact in {sum(r['circles'] == r['groups'] for r in rows)} of {len(rows)} runs")
