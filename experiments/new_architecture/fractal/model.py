"""Fractal branching selector transformer.

Depth l (0-based) holds 3**(l+1) copies of transformer block l, arranged as a
ternary tree. Each token walks the tree: at depth l it sits at node n (one of
3**l), a per-node selector picks one of n's 3 children c = 3n + k, and the
token is processed by block copy c. Routing is per token and causal (the
selector only sees the token's own hidden state).

Selection is hard in the forward pass; the selector gets gradient through a
straight-through gate g = p_k / stop_grad(p_k) (value 1, d g = d p_k / p_k)
multiplying the block's residual contribution.

All copies at a depth start identical ("they are the same layer"). After every
optimizer step `average_(lam)` pulls each copy toward the mean of its group:
    W_c <- W_c + lam * (mean - W_c)
lam = 0: copies drift freely; lam = 1: copies are re-tied every step.
Group is either all copies at the depth ("depth") or the 3 siblings ("siblings").
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Grouped:
    """Per-token copy assignment, reorganised into a padded [G, P, *] layout
    over the G copies actually used, so every branch linear is one bmm."""

    def __init__(self, idx: torch.Tensor):
        M = idx.numel()
        order = torch.argsort(idx, stable=True)
        sidx = idx[order]
        used, counts = torch.unique_consecutive(sidx, return_counts=True)
        G, P = used.numel(), int(counts.max())
        starts = torch.cumsum(counts, 0) - counts
        gid = torch.repeat_interleave(torch.arange(G, device=idx.device), counts)
        pos = torch.arange(M, device=idx.device) - starts[gid]
        self.order, self.used, self.gid, self.pos, self.G, self.P, self.M = order, used, gid, pos, G, P, M

    def pack(self, x):  # x [M, d] -> [G, P, d]
        out = x.new_zeros(self.G, self.P, x.size(-1))
        return out.index_put((self.gid, self.pos), x[self.order])

    def unpack(self, y):  # [G, P, d] -> [M, d] in original order
        flat = y[self.gid, self.pos]
        out = torch.empty_like(flat)
        out[self.order] = flat
        return out


class BranchLinear(nn.Module):
    def __init__(self, n_copies, d_in, d_out, std=0.02):
        super().__init__()
        w = torch.randn(d_out, d_in) * std
        self.weight = nn.Parameter(w.unsqueeze(0).repeat(n_copies, 1, 1).contiguous())
        self.bias = nn.Parameter(torch.zeros(n_copies, d_out))

    def forward(self, xp, grp: Grouped):  # xp [G, P, d_in]
        w = self.weight.index_select(0, grp.used)
        b = self.bias.index_select(0, grp.used)
        return torch.baddbmm(b.unsqueeze(1), xp, w.transpose(1, 2))


class FractalBlock(nn.Module):
    def __init__(self, depth, d, n_head, branch=3, dropout=0.0):
        super().__init__()
        self.n_nodes, self.n_copies, self.branch = branch ** depth, branch ** (depth + 1), branch
        self.d, self.n_head = d, n_head
        self.ln_sel = nn.LayerNorm(d)
        self.selector = nn.Parameter(torch.zeros(self.n_nodes, d, branch))  # uniform at init
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = BranchLinear(self.n_copies, d, 3 * d)
        self.proj = BranchLinear(self.n_copies, 3 * 0 + d, d)
        self.fc1 = BranchLinear(self.n_copies, d, 4 * d)
        self.fc2 = BranchLinear(self.n_copies, 4 * d, d)
        self.drop = nn.Dropout(dropout)
        self.dropout = dropout

    def forward(self, x, node, tau=1.0):
        """x [B,T,d]; node [B,T] long (index at this depth). Returns x, child, aux."""
        B, T, d = x.shape
        h = self.ln_sel(x).reshape(-1, d)
        nflat = node.reshape(-1)
        logits = torch.bmm(h.unsqueeze(1), self.selector[nflat]).squeeze(1) / tau  # [M, 3]
        probs = logits.softmax(-1)
        if self.training:  # sample (Gumbel-max) for exploration; argmax at eval
            k = (logits + (-torch.empty_like(logits).exponential_().log())).argmax(-1)
        else:
            k = logits.argmax(-1)
        pk = probs.gather(1, k[:, None]).squeeze(1)
        gate = (pk / pk.detach()).view(B, T, 1)
        child = nflat * self.branch + k
        grp = Grouped(child)

        # attention with per-token weights
        a_in = grp.pack(self.ln1(x).reshape(-1, d))
        qkv = grp.unpack(self.qkv(a_in, grp)).view(B, T, 3 * d)
        q, kk, v = qkv.split(d, dim=2)
        q, kk, v = (t.view(B, T, self.n_head, d // self.n_head).transpose(1, 2) for t in (q, kk, v))
        att = F.scaled_dot_product_attention(q, kk, v, is_causal=True,
                                             dropout_p=self.dropout if self.training else 0.0)
        att = att.transpose(1, 2).reshape(-1, d)
        att = grp.unpack(self.proj(grp.pack(att), grp)).view(B, T, d)
        x = x + gate * self.drop(att)
        m_in = grp.pack(self.ln2(x).reshape(-1, d))
        m = self.fc2(F.gelu(self.fc1(m_in, grp)), grp)
        x = x + gate * self.drop(grp.unpack(m).view(B, T, d))

        # switch-style load balance over the 3 children of each node
        frac = F.one_hot(k, self.branch).float()
        aux = self.branch * (frac.mean(0) * probs.mean(0)).sum()
        stats = {"used": grp.G, "ent": float(-(probs.detach() * probs.detach().clamp_min(1e-9).log()).sum(-1).mean())}
        return x, child.view(B, T), aux, stats

    def branch_params(self):
        return [self.qkv.weight, self.qkv.bias, self.proj.weight, self.proj.bias,
                self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias]


class FractalGPT(nn.Module):
    def __init__(self, vocab_size=256, seq_len=128, d_model=256, n_layer=4, n_head=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(FractalBlock(l, d_model, n_head, dropout=dropout) for l in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight
        self.drop = nn.Dropout(dropout)
        self.last_stats = {}

    def forward(self, idx, tau=1.0):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        node = torch.zeros(B, T, dtype=torch.long, device=idx.device)
        aux = x.new_zeros(())
        stats = []
        for b in self.blocks:
            x, node, a, s = b(x, node, tau)
            aux = aux + a
            stats.append(s)
        self.last_stats = {"used": [s["used"] for s in stats], "ent": [round(s["ent"], 3) for s in stats]}
        return self.head(self.ln_f(x)), aux / len(self.blocks), node

    @torch.no_grad()
    def average_(self, lam, group="depth"):
        if lam <= 0:
            return
        for b in self.blocks:
            for p in b.branch_params():
                if group == "depth":
                    mean = p.mean(0, keepdim=True)
                    p.lerp_(mean.expand_as(p), lam)
                else:  # siblings: copies 3n, 3n+1, 3n+2
                    v = p.view(-1, b.branch, *p.shape[1:])
                    v.lerp_(v.mean(1, keepdim=True).expand_as(v), lam)

    @torch.no_grad()
    def spread(self):
        """Mean relative distance of copies from their depth mean, per depth."""
        out = []
        for b in self.blocks:
            w = b.fc1.weight
            m = w.mean(0, keepdim=True)
            out.append(round(float((w - m).norm() / (m.norm() * w.size(0) ** 0.5 + 1e-12)), 4))
        return out
