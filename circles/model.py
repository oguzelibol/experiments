"""Shared autoregressive model conditioned on a person embedding.

The person embedding is a set of layerwise multiplicative gains, one vector per
layer, all initialised to 1 (neutral). Every person starts with an identical
copy of the network and the same neutral embedding.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class CircleLM(nn.Module):
    def __init__(self, vocab=32, d=64, n_layers=2):
        super().__init__()
        self.vocab, self.d, self.n_layers = vocab, d, n_layers
        self.tok = nn.Embedding(vocab, d)
        self.rnns = nn.ModuleList([nn.GRU(d, d, batch_first=True) for _ in range(n_layers)])
        self.out = nn.Linear(d, vocab)

    @property
    def emb_shape(self):
        return (self.n_layers + 1, self.d)

    def neutral_embedding(self):
        return torch.ones(self.emb_shape)

    def forward(self, x, gains):
        """x: (B, T) tokens. gains: (L+1, d) or (B, L+1, d)."""
        if gains.dim() == 2:
            gains = gains.unsqueeze(0).expand(x.size(0), -1, -1)
        h = self.tok(x) * gains[:, None, 0]
        for l, rnn in enumerate(self.rnns):
            h = h + rnn(h)[0]
            h = h * gains[:, None, l + 1]
        return self.out(h)

    def nll(self, x, gains, reduce=True):
        logits = self(x[:, :-1].clamp(min=0), gains)
        tgt = x[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, self.vocab), tgt.reshape(-1),
                               ignore_index=-1, reduction="none").view(tgt.shape)
        mask = (tgt != -1).float()
        per_seq = (loss * mask).sum(1) / mask.sum(1).clamp(min=1)
        return per_seq.mean() if reduce else per_seq

    @torch.no_grad()
    def generate(self, gains, n=1, max_len=18, bos=0, eos=1, temperature=1.0):
        x = torch.full((n, 1), bos, dtype=torch.long)
        done = torch.zeros(n, dtype=torch.bool)
        for _ in range(max_len):
            logits = self(x, gains)[:, -1] / temperature
            logits[:, bos] = -1e9
            nxt = torch.multinomial(F.softmax(logits, -1), 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
            x = torch.cat([x, nxt[:, None]], 1)
            done |= nxt == eos
            if done.all():
                break
        return [row.tolist()[: (row.tolist().index(eos) + 1) if eos in row.tolist() else None]
                for row in x]


def pad(seqs):
    T = max(len(s) for s in seqs)
    return torch.tensor([s + [-1] * (T - len(s)) for s in seqs])


def replicate(model, n):
    return [copy.deepcopy(model) for _ in range(n)]
