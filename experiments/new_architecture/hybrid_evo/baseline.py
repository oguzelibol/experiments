"""Plain backprop learner with the same interface, for apples-to-apples comparison."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .genome import Genome
from .model import GenomeLM


class BackpropBaseline:
    def __init__(self, genome: Genome | None = None, vocab_size: int = 256, seed: int = 0, device: str | None = None, grad_clip: float = 1.0):
        torch.manual_seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        g = genome or Genome()
        self.model = GenomeLM(g, vocab_size).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=g.lr, weight_decay=g.weight_decay, betas=(0.9, 0.98))
        self.vocab_size, self.grad_clip, self.forward_tokens = vocab_size, grad_clip, 0

    def train_step(self, x, y):
        x, y = x.to(self.device), y.to(self.device)
        self.model.train()
        loss = F.cross_entropy(self.model(x).reshape(-1, self.vocab_size), y.reshape(-1))
        self.opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip); self.opt.step()
        self.forward_tokens += 3 * x.numel()
        return {"prequential_loss": loss.item(), "forward_tokens": self.forward_tokens}

    @torch.no_grad()
    def eval_loss(self, x, y):
        self.model.eval()
        x, y = x.to(self.device), y.to(self.device)
        return F.cross_entropy(self.model(x).reshape(-1, self.vocab_size), y.reshape(-1)).item()

    def num_params(self):
        return self.model.num_params()


def make_baseline(ctx) -> BackpropBaseline:
    """Control for the evaluator: the hybrid's starting genome trained by plain backprop."""
    return BackpropBaseline(seed=ctx.seed, vocab_size=ctx.vocab_size, device=ctx.device)
