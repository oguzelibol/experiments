"""H1: does accuracy predicted from d' alone match measured accuracy, across every run?"""
import glob, json
import numpy as np
rows = [json.loads(l) for p in glob.glob("results/*.jsonl") for l in open(p) if "scale_pred" not in p]
for reader in ("post", "pre"):
    for K in (1, 4, 12):
        a = np.array([r[f"id{K}_{reader}"] for r in rows]); p = np.array([r[f"pred{K}_{reader}"] for r in rows])
        print(f"{reader} K={K:2d}: runs={len(a)} mean |pred-actual|={np.abs(a-p).mean():.3f} max={np.abs(a-p).max():.3f} "
              f"bias={np.mean(p-a):+.3f} corr={np.corrcoef(a,p)[0,1]:.3f}")
