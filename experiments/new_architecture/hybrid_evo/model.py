"""Build a causal LM (byte-level by default) from a Genome, and inherit weights."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .genome import Block, Genome


class AttnBlock(nn.Module):
    def __init__(self, d: int, b: Block, dropout: float):
        super().__init__()
        self.n_head = b.n_head
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.dropout = dropout
        nn.init.zeros_(self.out.weight)  # new block starts as identity in the residual stream

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return x + self.out(y.transpose(1, 2).reshape(B, T, D))


class MLPBlock(nn.Module):
    def __init__(self, d: int, b: Block, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.up = nn.Linear(d, b.ff_mult * d)
        self.out = nn.Linear(b.ff_mult * d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return x + self.drop(self.out(F.gelu(self.up(self.ln(x)))))


class ConvBlock(nn.Module):
    """Causal depthwise conv + gated pointwise mix (cheap local token mixing)."""

    def __init__(self, d: int, b: Block, dropout: float):
        super().__init__()
        self.k = b.kernel
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, b.kernel, groups=d)
        self.gate = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.ln(x).transpose(1, 2)
        h = self.conv(F.pad(h, (self.k - 1, 0))).transpose(1, 2)
        a, g = self.gate(h).chunk(2, dim=-1)
        return x + self.drop(self.out(a * torch.sigmoid(g)))


BLOCKS = {"attn": AttnBlock, "mlp": MLPBlock, "conv": ConvBlock}


class GenomeLM(nn.Module):
    """nn.Module mapping idx [B,T] (LongTensor) -> logits [B,T,vocab]."""

    def __init__(self, genome: Genome, vocab_size: int = 256, max_len: int = 1024):
        super().__init__()
        d = genome.d_model
        self.genome = genome
        self.vocab_size = vocab_size
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleDict({f"b{b.id}": BLOCKS[b.kind](d, b, genome.dropout) for b in genome.blocks})
        self.order = [f"b{b.id}" for b in genome.blocks]
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        nn.init.normal_(self.tok.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.01)
        if genome.tie_embeddings:
            self.head.weight = self.tok.weight

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for name in self.order:
            x = self.blocks[name](x)
        return self.head(self.ln_f(x))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def inherit_weights(child: nn.Module, parent: nn.Module) -> int:
    """Copy parent weights into child wherever parameter names match.

    Blocks are named by stable id, so inserted/removed/swapped blocks keep their
    weights. If a shape differs (e.g. d_model widened, ff_mult changed) the
    overlapping slice is copied and the rest keeps the child's own init; with
    zero-init output projections that keeps the function close to the parent's.
    Returns the number of scalars copied.
    """
    psd = parent.state_dict()
    copied = 0
    for name, t in child.state_dict().items():
        if name not in psd:
            continue
        s = psd[name]
        if s.shape == t.shape:
            t.copy_(s); copied += t.numel()
        elif s.dim() == t.dim():
            sl = tuple(slice(0, min(a, b)) for a, b in zip(s.shape, t.shape))
            t[sl].copy_(s[sl]); copied += t[sl].numel()
    return copied
