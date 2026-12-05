"""Small byte-level GPT baseline (pre-LN, learned positions, tied embeddings).

Default size and optimizer settings are a first guess, not tuned yet.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .learner import BackpropLearner, RunContext


class Block(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_head, self.dropout = n_head, dropout
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size=256, seq_len=256, d_model=256, n_layer=4, n_head=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.drop = nn.Dropout(dropout)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        T = idx.size(1)
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def make_baseline(ctx: RunContext, d_model=256, n_layer=4, n_head=4, dropout=0.1,
                  lr=2e-3, weight_decay=0.1, warmup_frac=0.05, schedule="cosine",
                  passes=1) -> BackpropLearner:
    """Baseline factory. `schedule` is 'cosine' (decay to 10% at the budget) or
    'constant' (warmup then flat). With cosine, intermediate points of the
    curve are under-annealed relative to a run tuned for that budget."""
    torch.manual_seed(ctx.seed)
    model = TinyGPT(ctx.vocab_size, ctx.seq_len, d_model, n_layer, n_head, dropout).to(ctx.device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    total = ctx.total_steps
    warm = max(1, int(warmup_frac * total))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        if schedule == "constant":
            return 1.0
        p = min(1.0, (step - warm) / max(1, total - warm))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    return BackpropLearner(model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda), passes=passes)
