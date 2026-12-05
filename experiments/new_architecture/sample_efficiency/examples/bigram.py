"""A count-based bigram learner: no gradients at all.

Shows that the evaluator only needs train_step / eval_loss, and gives a cheap
reference curve (a byte bigram model plateaus around 3.3 bpb on English text).
"""
import torch

from ..learner import RunContext


class BigramCounts:
    def __init__(self, vocab_size: int, alpha: float = 0.1, device: str = "cpu"):
        self.counts = torch.zeros(vocab_size, vocab_size, device=device)
        self.alpha = alpha

    def train_step(self, x, y):
        self.counts.index_put_((x.reshape(-1), y.reshape(-1)),
                               torch.ones(x.numel(), device=x.device), accumulate=True)
        return {"forward_tokens": 0}

    @torch.no_grad()
    def eval_loss(self, x, y):
        logp = torch.log_softmax(torch.log(self.counts + self.alpha), dim=-1)
        return -logp[x.reshape(-1), y.reshape(-1)].mean().item()

    def num_params(self):
        return self.counts.numel()


def make_bigram(ctx: RunContext, alpha: float = 0.1):
    return BigramCounts(ctx.vocab_size, alpha, ctx.device)
