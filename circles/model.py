"""Shared autoregressive model conditioned on a person embedding (vectorised over people).

Every person owns a copy of the same small GRU language model. All copies are stored
stacked along a leading "person" axis so that the whole population trains in one batched
pass. The person embedding is a set of layerwise multiplicative gains, one vector per
layer, all initialised to 1 (neutral), and/or the person's half of a low-rank (LoRA) adapter,
initialised to 0 (neutral). Everyone starts with identical weights.

LoRA. Every weight matrix W (token table, both matrices of each GRU layer, output layer) becomes
W + B_p A. A (rank x d) belongs to the network: it is trained and averaged like every other
weight, so everyone shares it. B_p (rows x rank) belongs to the person and *is* (part of) their
embedding. Because A is shared, two people's B are directly comparable, so embedding distance,
matching and the spring all work on the flattened adapter itself.
"""
import torch
import torch.nn.functional as F


def init_params(n_people, vocab, d, n_layers, seed=0, rank=0):
    g = torch.Generator().manual_seed(seed)
    k = 1.0 / d ** 0.5

    def u(*shape):
        return (torch.rand(*shape, generator=g) * 2 - 1) * k
    one = {"tok": torch.randn(vocab, d, generator=g), "out_w": u(vocab, d), "out_b": torch.zeros(vocab)}
    for l in range(n_layers):
        one[f"wi{l}"], one[f"wh{l}"] = u(3 * d, d), u(3 * d, d)
        one[f"bi{l}"], one[f"bh{l}"] = u(3 * d), u(3 * d)
    if rank:   # the shared half of the adapters, drawn last so the base weights do not depend on rank
        for name in lora_names(n_layers):
            one["la_" + name] = u(rank, d)
    return {name: t.unsqueeze(0).repeat(n_people, *([1] * t.dim())).contiguous() for name, t in one.items()}


def n_layers_of(P):
    return sum(1 for k in P if k.startswith("wi"))


SITES = ("layers", "layers+gi", "layers+gi+gh")


def lora_names(n_layers):
    return ["tok"] + [f"w{s}{l}" for l in range(n_layers) for s in "ih"] + ["out_w"]


def lora_rows(name, d, vocab):
    return 3 * d if name[0] == "w" else vocab


def parse_sites(sites):
    """"layers+gi+gh" -> multipliers; "lora8" -> a rank-8 adapter only; "layers+gi+gh+lora4" -> both."""
    parts = [p for p in sites.split("+") if p]
    rank = sum(int(p[4:]) for p in parts if p.startswith("lora"))
    gains = [p for p in parts if not p.startswith("lora")]
    assert gains in ([], ["layers"], ["layers", "gi"], ["layers", "gi", "gh"]), sites
    return len(gains), rank


def emb_size(d, n_layers, sites="layers", vocab=32):
    """Length of the person embedding. "layers": one gain vector on the token embedding and one
    on each layer's output. "+gi" / "+gh": also gains on each layer's input-side / hidden-side
    gate pre-activations (3 gates x d each). Every gain is a multiplier that starts at 1.
    "loraR": the person's half of a rank-R adapter on every weight matrix, starting at 0."""
    n_gain, rank = parse_sites(sites)
    gains = ((n_layers + 1) * d if n_gain else 0) + 3 * d * n_layers * max(n_gain - 1, 0)
    return gains + rank * sum(lora_rows(n, d, vocab) for n in lora_names(n_layers))


def init_emb(n_people, d, n_layers, sites="layers", vocab=32):
    """Neutral embedding: multipliers at 1, adapter at 0."""
    n_gain, rank = parse_sites(sites)
    n = emb_size(d, n_layers, sites, vocab)
    n_lora = rank * sum(lora_rows(m, d, vocab) for m in lora_names(n_layers))
    E = torch.ones(n_people, n)
    E[:, n - n_lora:] = 0
    return E


def circle_mask(d, n_layers, sites, vocab, circle_rank):
    """Which entries of the embedding belong to the circle: the last `circle_rank` rank
    components of every adapter matrix. The rest of the embedding is personal."""
    n_gain, rank = parse_sites(sites)
    assert 0 < circle_rank <= rank, "circle_rank needs an adapter of at least that rank"
    n = emb_size(d, n_layers, sites, vocab)
    parts = []
    for name in lora_names(n_layers):
        m = torch.zeros(lora_rows(name, d, vocab), rank, dtype=torch.bool)
        m[:, rank - circle_rank:] = True
        parts.append(m.flatten())
    lora = torch.cat(parts)
    return torch.cat([torch.zeros(n - len(lora), dtype=torch.bool), lora])


def split_emb(g, P):
    """g: (A, B, n_emb) -> layer gains (A,B,L+1,d), gi gains (A,B,L,3,d), gh gains, and the
    person's adapter halves {name: (A, B, rows, rank)}. Parts that are not in use are None.
    The layout is inferred from the parameters and the embedding length."""
    d, L, vocab = P["tok"].shape[-1], n_layers_of(P), P["tok"].shape[1]
    rank = P["la_tok"].shape[1] if "la_tok" in P else 0
    lora = None
    if rank:
        lora, end = {}, g.shape[-1]
        for name in reversed(lora_names(L)):
            rows = lora_rows(name, d, vocab)
            lora[name] = g[..., end - rows * rank:end].reshape(*g.shape[:-1], rows, rank)
            end -= rows * rank
        g = g[..., :end]
    n = g.shape[-1]
    base = (L + 1) * d
    lay = g[..., :base].reshape(*g.shape[:-1], L + 1, d) if n else None
    gi = g[..., base:base + 3 * d * L].reshape(*g.shape[:-1], L, 3, d) if n > base else None
    gh = g[..., base + 3 * d * L:].reshape(*g.shape[:-1], L, 3, d) if n > base + 3 * d * L else None
    return lay, gi, gh, lora


def effective(P, lora):
    """Weights with each person's adapter folded in: W + B_p A. Needs one embedding per person."""
    if lora is None:
        return P
    Q = dict(P)
    for name, Bp in lora.items():
        assert Bp.shape[1] == 1, "with an adapter, pass one embedding per network copy: (A, 1, n_emb)"
        Q[name] = P[name] + torch.bmm(Bp[:, 0], P["la_" + name])
    return Q


def forward(P, x, gains):
    """P: stacked params (A, ...). x: (A, B, T) tokens. gains: (A, B, n_emb), or (A, 1, n_emb)
    when every sequence of a copy uses the same embedding (required with an adapter).
    -> logits (A, B, T, V)."""
    A, B, T = x.shape
    d = P["tok"].shape[-1]
    gains, g_in, g_hid, lora = split_emb(gains, P)
    P = effective(P, lora)
    h = torch.gather(P["tok"], 1, x.reshape(A, B * T, 1).expand(-1, -1, d)).view(A, B, T, d)
    if gains is not None:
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
        h = h + torch.stack(outs, 2)
        if gains is not None:
            h = h * gains[:, :, None, l + 1]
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
    gb = gains[:, None]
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
