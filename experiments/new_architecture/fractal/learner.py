"""Evaluator adapter for the fractal network."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from sample_efficiency.learner import RunContext
from .model import FractalGPT


class FractalLearner:
    def __init__(self, model, opt, sched, lam, group, aux_coef, grad_clip=1.0):
        self.model, self.opt, self.sched = model, opt, sched
        self.lam, self.group, self.aux_coef, self.grad_clip = lam, group, aux_coef, grad_clip
        self.step = 0

    def _ce(self, logits, y):
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

    def train_step(self, x, y):
        self.model.train()
        logits, aux, _ = self.model(x)
        ce = self._ce(logits, y)
        loss = ce + self.aux_coef * aux
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        self.opt.step()
        self.model.average_(self.lam, self.group)
        if self.sched is not None:
            self.sched.step()
        self.step += 1
        st = {"loss": ce.item(), "aux": aux.item(), "forward_tokens": x.numel()}
        if self.step % 100 == 0:
            print(f"  step {self.step} ce {ce.item():.3f} used {self.model.last_stats['used']} "
                  f"ent {self.model.last_stats['ent']} spread {self.model.spread()}", flush=True)
        return st

    @torch.no_grad()
    def eval_loss(self, x, y):
        self.model.eval()
        logits, _, _ = self.model(x)
        return self._ce(logits, y).item()

    def num_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def active_params(self):
        """Parameters one token actually uses (one copy per depth)."""
        tot = 0
        for n, p in self.model.named_parameters():
            if any(n.endswith(s) for s in ("qkv.weight", "qkv.bias", "proj.weight", "proj.bias",
                                           "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")):
                tot += p[0].numel()
            elif "selector" in n:
                tot += p[0].numel()
            else:
                tot += p.numel()
        return tot


def make_learner(ctx: RunContext, d_model=256, n_layer=4, n_head=4, dropout=0.1, lam=0.1,
                 group="depth", aux_coef=0.01, lr=2e-3, weight_decay=0.1, warmup_frac=0.05,
                 threads=None):
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(ctx.seed)
    model = FractalGPT(ctx.vocab_size, ctx.seq_len, d_model, n_layer, n_head, dropout).to(ctx.device)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "selector" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "selector" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    total, warm = ctx.total_steps, max(1, int(warmup_frac * ctx.total_steps))

    def lr_lambda(s):  # same schedule as the tinygpt baseline
        if s < warm:
            return (s + 1) / warm
        p = min(1.0, (s - warm) / max(1, total - warm))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    return FractalLearner(model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), lam, group, aux_coef)
