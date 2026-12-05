"""Model-agnostic sample-efficiency evaluator for byte-level language modeling.

    from sample_efficiency import evaluate, compare, RunContext, BackpropLearner
"""
from .learner import BackpropLearner, Learner, RunContext
from .evaluate import compare, evaluate, format_report, plot_curves
from .baseline import TinyGPT, make_baseline

__all__ = ["BackpropLearner", "Learner", "RunContext", "evaluate", "compare",
           "format_report", "plot_curves", "TinyGPT", "make_baseline"]
