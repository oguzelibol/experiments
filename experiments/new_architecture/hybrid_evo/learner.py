"""HybridEvoLearner: evolution over architecture + hyperparameters, backprop on weights.

Plugs into the sample-efficiency evaluator as a learner with
    train_step(x, y) -> dict      # may learn
    eval_loss(x, y)  -> float     # mean CE in nats/token, no learning
    num_params()     -> int

How one train_step works (every member sees the same batch, so data is counted once):
  1. Prequential fitness: each member is scored on (x, y) BEFORE training on it.
     That is a free, unbiased held-out estimate of how well each member is
     learning from the stream, which is exactly what sample efficiency rewards.
  2. Each member takes `inner_steps` backprop steps on (x, y).
  3. Every `gen_steps` steps, truncation selection: the worst members are replaced
     by mutated copies of the best ones, which inherit the parent's weights
     (Lamarckian) and optimizer moments where shapes match.
eval_loss uses the current best member (or the top-k ensemble if ensemble_k > 1).
"""
from __future__ import annotations

import copy
import random

import torch
import torch.nn.functional as F

from .genome import Genome, mutate
from .model import GenomeLM, inherit_weights


class Member:
    def __init__(self, genome: Genome, vocab_size: int, device, parent: "Member | None" = None):
        self.genome = genome
        self.model = GenomeLM(genome, vocab_size).to(device)
        if parent is not None:
            inherit_weights(self.model, parent.model)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=genome.lr, weight_decay=genome.weight_decay, betas=(0.9, 0.98))
        if parent is not None:
            _inherit_adam_state(self, parent)
        self.fitness_ema: float | None = parent.fitness_ema if parent is not None else None
        self.age = 0
        self.lineage = (parent.lineage + "|" if parent else "")


def _inherit_adam_state(child: Member, parent: Member) -> None:
    pp = dict(parent.model.named_parameters())
    for name, p in child.model.named_parameters():
        q = pp.get(name)
        if q is None or q.shape != p.shape or q not in parent.opt.state:
            continue
        st = parent.opt.state[q]
        child.opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}


class HybridEvoLearner:
    def __init__(
        self,
        pop_size: int = 6,
        n_elite: int = 2,
        gen_steps: int = 50,
        inner_steps: int = 1,
        fitness_decay: float = 0.9,
        ensemble_k: int = 1,
        init_genome: Genome | None = None,
        vocab_size: int = 256,
        grad_clip: float = 1.0,
        seed: int = 0,
        device: str | None = None,
        max_params: int | None = None,
    ):
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vocab_size = vocab_size
        self.pop_size, self.n_elite, self.gen_steps = pop_size, n_elite, gen_steps
        self.inner_steps, self.fitness_decay, self.ensemble_k = inner_steps, fitness_decay, ensemble_k
        self.grad_clip, self.max_params = grad_clip, max_params
        base = init_genome or Genome()
        # Initial population: base genome plus a few mutations of it (fresh weights).
        self.pop = [Member(base, vocab_size, self.device)]
        while len(self.pop) < pop_size:
            g, _ = mutate(base, self.rng)
            self.pop.append(Member(g, vocab_size, self.device))
        self.step = 0
        self.forward_tokens = 0
        self.log: list[dict] = []

    # ---------------------------------------------------------------- evaluator API
    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        x, y = x.to(self.device), y.to(self.device)
        ntok = x.numel()
        preq = []
        for m in self.pop:
            m.model.train()
            for i in range(self.inner_steps):
                logits = m.model(x)
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))
                if i == 0:  # loss before any update on this batch = prequential score
                    l0 = loss.item()
                    m.fitness_ema = l0 if m.fitness_ema is None else self.fitness_decay * m.fitness_ema + (1 - self.fitness_decay) * l0
                    preq.append(l0)
                m.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.model.parameters(), self.grad_clip)
                m.opt.step()
                self.forward_tokens += 3 * ntok  # fwd + ~2x for bwd
            m.age += 1
        self.step += 1
        stats = {
            "prequential_loss_best": min(preq),
            "prequential_loss_mean": sum(preq) / len(preq),
            "forward_tokens": self.forward_tokens,
            "best_genome": self.best().genome.describe(),
        }
        if self.step % self.gen_steps == 0:
            stats["generation"] = self._select_and_mutate()
        return stats

    @torch.no_grad()
    def eval_loss(self, x: torch.Tensor, y: torch.Tensor) -> float:
        x, y = x.to(self.device), y.to(self.device)
        members = self.ranked()[: self.ensemble_k]
        probs = None
        for m in members:
            m.model.eval()
            p = F.softmax(m.model(x).float(), dim=-1)
            probs = p if probs is None else probs + p
        probs = probs / len(members)
        return F.nll_loss(torch.log(probs.clamp_min(1e-12)).reshape(-1, self.vocab_size), y.reshape(-1)).item()

    def num_params(self) -> int:
        return sum(m.model.num_params() for m in self.ranked()[: self.ensemble_k])

    # ---------------------------------------------------------------- evolution
    def ranked(self) -> list[Member]:
        return sorted(self.pop, key=lambda m: m.fitness_ema if m.fitness_ema is not None else float("inf"))

    def best(self) -> Member:
        return self.ranked()[0]

    def _select_and_mutate(self) -> dict:
        ranked = self.ranked()
        elites = ranked[: self.n_elite]
        children, ops = [], []
        for _ in range(self.pop_size - self.n_elite):
            parent = self.rng.choice(elites)
            for _try in range(10):
                g, op = mutate(parent.genome, self.rng)
                child = Member(g, self.vocab_size, self.device, parent=parent)
                if self.max_params is None or child.model.num_params() <= self.max_params:
                    break
            child.lineage = parent.lineage + op
            children.append(child); ops.append(op)
        self.pop = elites + children
        rec = {
            "step": self.step,
            "elite_fitness": [round(m.fitness_ema, 4) for m in elites],
            "elite_genomes": [m.genome.describe() for m in elites],
            "mutations": ops,
        }
        self.log.append(rec)
        return rec


def make_learner(ctx) -> HybridEvoLearner:
    """Factory for the sample_efficiency evaluator (ctx is its RunContext)."""
    return HybridEvoLearner(seed=ctx.seed, vocab_size=ctx.vocab_size, device=ctx.device)
