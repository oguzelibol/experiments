"""Shared autoregressive model conditioned on a person embedding (vectorised over people).

Every person owns a copy of the same small GRU language model. All copies are stored
stacked along a leading "person" axis so that the whole population trains in one batched
pass. The person embedding is a set of layerwise multiplicative gains, one vector per
layer, all initialised to 1 (neutral). Everyone starts with identical weights.
"""
import torch
import torch.nn.functional as F


def init_params(n_people, vocab, d, n_layers, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = 1.0 / d ** 0.5

    def u(*shape):
        return (torch.rand(*shape, generator=g) * 2 - 1) * k
    one = {"tok": torch.randn(vocab, d, generator=g), "out_w": u(vocab, d), "out_b": torch.zeros(vocab)}
    for l in range(n_layers):
        one[f"wi{l}"], one[f"wh{l}"] = u(3 * d, d), u(3 * d, d)
        one[f"bi{l}"], one[f"bh{l}"] = u(3 * d), u(3 * d)
    return {name: t.unsqueeze(0).repeat(n_people, *([1] * t.dim())).contiguous() for name, t in one.items()}


def n_layers_of(P):
    return sum(1 for k in P if k.startswith("wi"))


SITES = ("layers", "layers+gi", "layers+gi+gh")


def emb_size(d, n_layers, sites="layers"):
    """Length of the person embedding. "layers": one gain vector on the token embedding and one
    on each layer's output. "+gi" / "+gh": also gains on each layer's input-side / hidden-side
    gate pre-activations (3 gates x d each). Every entry is a multiplier that starts at 1."""
    return (n_layers + 1) * d + 3 * d * n_layers * (sites.count("+"))


def split_gains(g, d, L):
    """g: (A, B, n_emb) -> layer gains (A,B,L+1,d), gi gains (A,B,L,3,d) or None, gh gains or None."""
    n = g.shape[-1]
    base = (L + 1) * d
    lay = g[..., :base].reshape(*g.shape[:-1], L + 1, d)
    gi = g[..., base:base + 3 * d * L].reshape(*g.shape[:-1], L, 3, d) if n > base else None
    gh = g[..., base + 3 * d * L:].reshape(*g.shape[:-1], L, 3, d) if n > base + 3 * d * L else None
    return lay, gi, gh


def forward(P, x, gains):
    """P: stacked params (A, ...). x: (A, B, T) tokens. gains: (A, B, n_emb). -> logits (A, B, T, V)."""
    A, B, T = x.shape
    d = P["tok"].shape[-1]
    gains, g_in, g_hid = split_gains(gains, d, n_layers_of(P))
    h = torch.gather(P["tok"], 1, x.reshape(A, B * T, 1).expand(-1, -1, d)).view(A, B, T, d)
    h = h * gains[:, :, None, 0]
    for l in range(n_layers_of(P)):
        wi_t, wh_t = P[f"wi{l}"].transpose(1, 2), P[f"wh{l}"].transpose(1, 2)
        bi, bh = P[f"bi{l}"][:, None], P[f"bh{l}"][:, None]
        # unbind (not indexing/chunk) keeps the backward pass cheap: its gradient is one stack.
        gi_all = (torch.bmm(h.reshape(A, B * T, d), wi_t) + bi).view(A, B, T, 3, d)
        if g_in is not None:
            gi_all = gi_all * g_in[:, :, None, l]
        gi_all = gi_all.unbind(2)
        s = torch.zeros(A, B, d)
        outs = []
        for t in range(T):
            i_r, i_z, i_n = gi_all[t].unbind(2)
            gh = (torch.bmm(s, wh_t) + bh).view(A, B, 3, d)
            if g_hid is not None:
                gh = gh * g_hid[:, :, l]
            h_r, h_z, h_n = gh.unbind(2)
            r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
            s = (1 - z) * torch.tanh(i_n + r * h_n) + z * s
            outs.append(s)
        h = (h + torch.stack(outs, 2)) * gains[:, :, None, l + 1]
    return torch.matmul(h, P["out_w"].transpose(1, 2)[:, None]) + P["out_b"][:, None, None]


def nll(P, x, gains, per_token=True):
    """Negative log-likelihood per sequence, (A, B). Padding is -1."""
    logits = forward(P, x[..., :-1].clamp(min=0), gains)
    tgt = x[..., 1:]
    lp = F.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (tgt >= 0).float()
    s = -(lp * mask).sum(-1)
    return s / mask.sum(-1).clamp(min=1) if per_token else s


@torch.no_grad()
def generate(P, gains, n, max_len=16, bos=0, eos=1, seed=0):
    """Sample n utterances per person. gains (A, n_emb). Returns tokens (A, n, <=max_len+2), -1 padded."""
    g = torch.Generator().manual_seed(seed)
    A = gains.shape[0]
    gb = gains[:, None].expand(-1, n, -1)
    x = torch.full((A, n, 1), bos, dtype=torch.long)
    done = torch.zeros(A, n, dtype=torch.bool)
    for _ in range(max_len):
        logits = forward(P, x.clamp(min=0), gb)[:, :, -1]
        logits[..., bos] = -1e9
        nxt = torch.multinomial(F.softmax(logits, -1).view(A * n, -1), 1, generator=g).view(A, n)
        nxt = torch.where(done, torch.full_like(nxt, -1), nxt)
        x = torch.cat([x, nxt[..., None]], -1)
        done |= nxt == eos
    last = torch.where(done, torch.full((A, n), -1), torch.full((A, n), eos))
    return torch.cat([x, last[..., None]], -1)
