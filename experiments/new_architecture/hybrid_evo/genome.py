"""Genome: the part of the model that evolution searches over.

A genome describes an architecture (a stack of residual blocks, each with a stable
id) plus training hyperparameters. Weights are NOT in the genome: they live in the
built model and are inherited parent -> child by matching block ids (Lamarckian
inheritance), so evolution never throws away what backprop learned.
"""
from __future__ import annotations

import copy
import itertools
import math
import random
from dataclasses import dataclass, field

BLOCK_TYPES = ("attn", "mlp", "conv")
D_MODELS = (32, 48, 64, 96, 128, 192, 256)

_next_id = itertools.count(1)


def new_block_id() -> int:
    return next(_next_id)


@dataclass
class Block:
    kind: str  # one of BLOCK_TYPES
    id: int = field(default_factory=new_block_id)
    n_head: int = 4  # attn only
    ff_mult: int = 4  # mlp only
    kernel: int = 4  # conv only (causal depthwise kernel size)


@dataclass
class Genome:
    d_model: int = 64
    blocks: list[Block] = field(default_factory=lambda: [Block("attn"), Block("mlp"), Block("attn"), Block("mlp")])
    lr: float = 3e-3
    weight_decay: float = 0.01
    dropout: float = 0.0
    tie_embeddings: bool = True

    def describe(self) -> str:
        body = " ".join(
            f"{b.kind[0].upper()}{b.n_head if b.kind == 'attn' else b.ff_mult if b.kind == 'mlp' else b.kernel}"
            for b in self.blocks
        )
        return f"d{self.d_model} [{body}] lr={self.lr:.1e} wd={self.weight_decay:.2g} do={self.dropout:.2g}"


def _valid_heads(d_model: int) -> list[int]:
    return [h for h in (1, 2, 4, 8) if d_model % h == 0 and d_model // h >= 8]


def mutate(g: Genome, rng: random.Random, max_blocks: int = 8, max_d_model: int = 256) -> tuple[Genome, str]:
    """Return a mutated copy and a short label of what changed.

    Structural mutations are chosen so that, combined with zero-initialised
    output projections (see model.py), the child computes (nearly) the same
    function as the parent right after inheritance.
    """
    c = copy.deepcopy(g)
    ops = ["lr", "wd", "dropout", "add_block", "remove_block", "change_block", "widen", "swap"]
    weights = [3, 1, 1, 2, 1, 1, 1, 1]
    op = rng.choices(ops, weights)[0]
    if op == "lr":
        c.lr = float(min(3e-2, max(1e-4, c.lr * math.exp(rng.gauss(0, 0.5)))))
    elif op == "wd":
        c.weight_decay = float(min(0.3, max(0.0, c.weight_decay * math.exp(rng.gauss(0, 0.7)) + rng.choice([0, 1e-3]))))
    elif op == "dropout":
        c.dropout = float(min(0.3, max(0.0, c.dropout + rng.gauss(0, 0.05))))
    elif op == "add_block" and len(c.blocks) < max_blocks:
        kind = rng.choice(BLOCK_TYPES)
        b = Block(kind, n_head=rng.choice(_valid_heads(c.d_model)), ff_mult=rng.choice((2, 4)), kernel=rng.choice((3, 4, 8)))
        c.blocks.insert(rng.randrange(len(c.blocks) + 1), b)
    elif op == "remove_block" and len(c.blocks) > 1:
        c.blocks.pop(rng.randrange(len(c.blocks)))
    elif op == "change_block":
        i = rng.randrange(len(c.blocks))
        b = c.blocks[i]
        if b.kind == "attn":
            b.n_head = rng.choice(_valid_heads(c.d_model))  # same weights, different head split
        elif b.kind == "mlp":
            b.ff_mult = rng.choice((2, 4, 8))
        else:
            b.kernel = rng.choice((3, 4, 8))
    elif op == "widen":
        bigger = [d for d in D_MODELS if d > c.d_model and d <= max_d_model]
        if bigger:
            c.d_model = bigger[0]
            for b in c.blocks:
                if b.kind == "attn" and b.n_head not in _valid_heads(c.d_model):
                    b.n_head = _valid_heads(c.d_model)[-1]
    elif op == "swap" and len(c.blocks) > 1:
        i, j = rng.sample(range(len(c.blocks)), 2)
        c.blocks[i], c.blocks[j] = c.blocks[j], c.blocks[i]
    else:
        op = "lr"
        c.lr = float(min(3e-2, max(1e-4, c.lr * math.exp(rng.gauss(0, 0.5)))))
    return c, op
