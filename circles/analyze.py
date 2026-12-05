"""Summarise experiment results: mean over seeds of the key metrics for each setting."""
import json
import sys
import glob
from collections import defaultdict

KEYS = ["id1_post", "id4_post", "id12_post", "pred4_post", "id4_pre", "eff_in_post", "dprime_post",
        "win_in4_post", "win_out4_post", "circles", "purity", "nll_post", "d_nn", "d_in", "d_out", "ai_person"]


def load(names):
    rows = []
    for n in names:
        for p in glob.glob(f"results/{n}.jsonl"):
            rows += [json.loads(l) for l in open(p)]
    return rows


def table(rows, keys=KEYS):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["exp"], json.dumps(r["set"], sort_keys=True))].append(r)
    print(f"{'exp':10s} {'setting':44s} n  " + " ".join(f"{k[:9]:>9s}" for k in keys))
    for (exp, s), rs in groups.items():
        vals = [sum(r[k] for r in rs) / len(rs) for k in keys]
        print(f"{exp:10s} {s[:44]:44s} {len(rs)}  " + " ".join(f"{v:9.3f}" for v in vals))


if __name__ == "__main__":
    table(load(sys.argv[1:] or ["*"]))
