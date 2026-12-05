"""CLI.

  python -m sample_efficiency --learner baseline --out baseline.json
  python -m sample_efficiency --learner mypkg.mymodel:make_learner --compare baseline.json --plot curves.png
"""
import argparse
import functools
import importlib
import json

from .baseline import make_baseline
from .evaluate import compare, evaluate, format_report, plot_curves


def load_factory(spec: str, kwargs: dict):
    if spec == "baseline":
        fn = make_baseline
    else:
        mod, attr = spec.split(":")
        fn = getattr(importlib.import_module(mod), attr)
    return functools.partial(fn, **kwargs) if kwargs else fn


def main():
    p = argparse.ArgumentParser(prog="sample_efficiency")
    p.add_argument("--learner", default="baseline", help="'baseline' or module.path:factory")
    p.add_argument("--learner-kwargs", default="{}", help="JSON kwargs for the factory")
    p.add_argument("--name", default=None)
    p.add_argument("--corpus", default="tinyshakespeare")
    p.add_argument("--budget", type=float, default=2e6, help="training tokens (bytes)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--evals", type=int, default=16)
    p.add_argument("--val-windows", type=int, default=256)
    p.add_argument("--unique-limit", type=float, default=None,
                   help="cap unique training tokens; the stream repeats (multi-epoch)")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="write result JSON here")
    p.add_argument("--compare", default=None, help="baseline result JSON to compare against")
    p.add_argument("--plot", default=None, help="write a learning-curve PNG here")
    a = p.parse_args()

    kwargs = json.loads(a.learner_kwargs)
    res = evaluate(load_factory(a.learner, kwargs), name=a.name or a.learner, corpus=a.corpus,
                   budget_tokens=int(a.budget), seeds=a.seeds, batch_size=a.batch_size, seq_len=a.seq_len,
                   n_evals=a.evals, val_windows=a.val_windows,
                   unique_limit=int(a.unique_limit) if a.unique_limit else None,
                   device=a.device, out_path=a.out)
    cmp = None
    others = [res]
    if a.compare:
        with open(a.compare) as f:
            base = json.load(f)
        cmp = compare(res, base)
        others.append(base)
    print(format_report(res, cmp))
    if a.plot:
        plot_curves(others, a.plot)


if __name__ == "__main__":
    main()
