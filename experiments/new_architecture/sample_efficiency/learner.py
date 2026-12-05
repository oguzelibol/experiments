"""The learner interface the evaluator talks to.

A learner is any object with:

    train_step(x, y) -> dict | None
        x, y: LongTensor [B, T], byte ids 0..255, y is x shifted left by one.
        Learn from this batch however you like (backprop, evolution, several
        passes over the same batch...). The evaluator counts B*T new tokens
        per call; anything you do with the batch inside the call is free in
        data terms. Optionally return stats, e.g. {"loss": ..,
        "forward_tokens": ..} where forward_tokens is the number of token
        positions you pushed through a forward pass (for compute reporting).

    eval_loss(x, y) -> float
        Mean next-token cross-entropy in nats over all B*T positions.
        Must not update anything.

Optional:
    num_params() -> int

`make_learner(ctx: RunContext)` builds one per seed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class RunContext:
    seed: int
    vocab_size: int
    seq_len: int
    batch_size: int
    budget_tokens: int
    device: str

    @property
    def total_steps(self) -> int:
        return math.ceil(self.budget_tokens / (self.batch_size * self.seq_len))


@runtime_checkable
class Learner(Protocol):
    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> Optional[dict]: ...
    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float: ...


LearnerFactory = Callable[[RunContext], Learner]


class BackpropLearner:
    """Adapter for any nn.Module mapping idx [B, T] -> logits [B, T, V]."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 scheduler=None, grad_clip: float | None = 1.0, passes: int = 1):
        """`passes` > 1 takes several optimizer steps on each batch (replay):
        more compute per token, same data."""
        self.model, self.opt, self.sched, self.grad_clip = model, optimizer, scheduler, grad_clip
        self.passes = passes

    def _loss(self, x, y):
        logits = self.model(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

    def train_step(self, x, y):
        self.model.train()
        for _ in range(self.passes):
            loss = self._loss(x, y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.opt.step()
        if self.sched is not None:
            self.sched.step()
        return {"loss": loss.item(), "forward_tokens": x.numel() * self.passes}

    @torch.no_grad()
    def eval_loss(self, x, y):
        self.model.eval()
        return self._loss(x, y).item()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())
