"""The circles training loop (vectorised over the whole population).

Each round:
  1. Match: every available person is paired with their nearest embedding, or, with
     probability `explore`, with a random person (often in another circle).
  2. Converse: the simulated people talk; we only observe the transcript and its duration.
  3. Social step: a spring between the two embeddings. The duration sets the distance the
     pair *should* be at (long/good -> near, short/bad -> far). If they are closer than that
     they are pushed apart, if further they are pulled together. This gives each person a
     *target* embedding.
  4. After `x_matches` conversations, a person's network and embedding are trained on their
     own utterances (self loss) plus anchor * ||e - e_target||^2, i.e. the gap between the
     new and the old embedding is a loss that is backpropagated into the network.
  5. Every `avg_every` rounds: re-form circles by clustering embeddings, average network
     weights within each circle, then circle leaders average across circles and pass the
     result back (hierarchical averaging). Embeddings are never averaged, except that with
     `circle_rank` > 0 that many rank components of the adapter are averaged inside each
     circle: a three-level model, personal / circle / population.
"""
from dataclasses import dataclass
import numpy as np
import torch

from model import init_params, nll, init_emb, parse_sites, circle_mask


@dataclass
class Config:
    n_people: int = 48
    n_groups: int = 4
    vocab: int = 32
    d: int = 48
    n_layers: int = 2
    emb_sites: str = "layers"    # what the embedding is: multipliers, a LoRA adapter ("lora8"), or both; see model.emb_size
    rounds: int = 300
    history: int = 30            # previous chats each person starts with
    history_cap: int = 300       # most recent utterances kept per person
    p_available: float = 0.8
    explore: float = 0.25        # chance of a random match instead of nearest neighbour
    max_turns: int = 20
    sec_per_token: float = 0.4   # simulated speaking rate, turns a transcript into seconds
    # --- social (push/pull) loss ---
    social: bool = True
    social_loss: str = "spring"  # "spring" or the first-draft "contrastive"
    good_seconds: float = 40.0   # an exchange longer than this counts as good, shorter as bad
    sharpness_seconds: float = 12.0  # how gradually "bad" turns into "good" around the threshold
    d_near: float = 0.05         # distance a pair should sit at after a very good exchange
    d_far: float = 0.30          # distance a pair should sit at after a very bad exchange
    k_pull: float = 1.0          # strength of the pull when a pair is too far
    k_push: float = 1.0          # strength of the push when a pair is too close
    social_lr: float = 0.15
    margin: float = 0.25         # contrastive loss only
    # --- local training ---
    anchor: float = 5.0          # weight of ||e - e_target||^2
    x_matches: int = 2           # train after this many conversations
    local_steps: int = 4
    batch: int = 32
    lr: float = 3e-3             # learning rate of the network weights
    emb_lr: float = 3e-2         # learning rate of the person embedding
    # --- circles and averaging ---
    averaging: bool = True
    avg_every: int = 10
    avg_scope: str = "circles"      # "circles": hierarchical (inside circles, then across); "population": one mean for everyone
    circle_rank: int = 0            # this many rank components of the adapter are shared by a circle; the rest stay personal
    circle_threshold: float = 0.6   # in units of the median embedding distance
    inner_mix: float = 1.0          # 1.0 = full average inside a circle
    outer_mix: float = 0.5          # everyone moves this far toward the cross-circle leader mean
    seed: int = 0
    log_every: int = 100


def target_distance(seconds, cfg):
    """Where a pair should sit given how long they talked."""
    goodness = torch.sigmoid((seconds - cfg.good_seconds) / cfg.sharpness_seconds)
    return cfg.d_far - (cfg.d_far - cfg.d_near) * goodness


def social_loss(d, seconds, turns, cfg):
    if cfg.social_loss == "spring":
        d_star = target_distance(seconds, cfg)
        return cfg.k_pull * torch.relu(d - d_star) ** 2 + cfg.k_push * torch.relu(d_star - d) ** 2
    s = (turns - 1) / (cfg.max_turns - 1)          # first draft: 0 = short, 1 = long
    return s * d ** 2 + (1 - s) * torch.relu(cfg.margin - d) ** 2


def pairwise_dist(E):
    """Root-mean-square distance between embeddings. E: (N, ...) -> (N, N)."""
    F = E.reshape(E.shape[0], -1)
    return torch.cdist(F, F) / F.shape[1] ** 0.5


def form_circles(E, threshold):
    """Single-linkage clustering: two people are in the same circle if a chain of pairs closer
    than threshold * (median distance) connects them. Circle sizes vary. Returns labels (N,)."""
    D = pairwise_dist(E).numpy()
    n = len(D)
    off = D[~np.eye(n, dtype=bool)]
    adj = D < threshold * (np.median(off) + 1e-9)
    labels = np.arange(n)
    while True:
        new = np.where(adj, labels[None, :], n).min(1)
        if (new == labels).all():
            break
        labels = new
    return np.unique(labels, return_inverse=True)[1]


@torch.no_grad()
def average_params(P, E, labels, cfg):
    """Hierarchical averaging, in place. Inside each circle the weights move toward the circle
    mean; then the circle leaders (member nearest the circle's centroid) average with each
    other and everyone moves toward that cross-circle mean. Embeddings are untouched."""
    if cfg.avg_scope == "population":
        for p in P.values():
            p.copy_(p.mean(0, keepdim=True).expand_as(p))
        return
    lab = torch.as_tensor(labels)
    C = int(lab.max()) + 1
    counts = torch.bincount(lab, minlength=C).float()
    for p in P.values():
        mean = torch.zeros(C, *p.shape[1:]).index_add_(0, lab, p) / counts.view(-1, *([1] * (p.dim() - 1)))
        p.lerp_(mean[lab], cfg.inner_mix)
    if C > 1 and cfg.outer_mix > 0:
        F = E.reshape(E.shape[0], -1)
        cent = torch.zeros(C, F.shape[1]).index_add_(0, lab, F) / counts[:, None]
        dist = (F - cent[lab]).norm(dim=1)
        leaders = [int(torch.where(lab == c)[0][dist[lab == c].argmin()]) for c in range(C)]
        for p in P.values():
            p.lerp_(p[leaders].mean(0, keepdim=True).expand_as(p), cfg.outer_mix)


@torch.no_grad()
def average_circle_part(E, labels, mask):
    """Three-level adapter, in place: the masked part of every embedding becomes its circle's
    mean, so circle members share it. The unmasked part stays personal."""
    lab = torch.as_tensor(labels)
    C = int(lab.max()) + 1
    part = E[:, mask]
    mean = torch.zeros(C, part.shape[1]).index_add_(0, lab, part) / torch.bincount(lab, minlength=C).float()[:, None]
    E[:, mask] = mean[lab]


class MaskedAdam:
    """Adam over stacked per-person tensors that only advances the people who train this step."""

    def __init__(self, tensors, lrs, betas=(0.9, 0.999), eps=1e-8):
        self.tensors, self.lrs, self.betas, self.eps = tensors, lrs, betas, eps
        self.m = {k: torch.zeros_like(v) for k, v in tensors.items()}
        self.v = {k: torch.zeros_like(v) for k, v in tensors.items()}
        self.t = torch.zeros(next(iter(tensors.values())).shape[0])

    @torch.no_grad()
    def step(self, grads, idx):
        b1, b2 = self.betas
        self.t[idx] += 1
        t = self.t[idx]
        for k, p in self.tensors.items():
            g = grads[k]
            shape = (-1, *([1] * (p.dim() - 1)))
            self.m[k][idx] = b1 * self.m[k][idx] + (1 - b1) * g
            self.v[k][idx] = b2 * self.v[k][idx] + (1 - b2) * g * g
            mhat = self.m[k][idx] / (1 - b1 ** t).view(shape)
            vhat = self.v[k][idx] / (1 - b2 ** t).view(shape)
            p[idx] -= self.lrs[k] * mhat / (vhat.sqrt() + self.eps)


class CirclesNetwork:
    def __init__(self, pop, cfg: Config):
        self.pop, self.cfg = pop, cfg
        N = cfg.n_people
        self.rng = np.random.default_rng(cfg.seed + 1000)
        self.gen = torch.Generator().manual_seed(cfg.seed + 2000)
        self.P = init_params(N, cfg.vocab, cfg.d, cfg.n_layers, cfg.seed, parse_sites(cfg.emb_sites)[1])  # everyone's network
        self.E = init_emb(N, cfg.d, cfg.n_layers, cfg.emb_sites, cfg.vocab)   # everyone's embedding
        self.cmask = circle_mask(cfg.d, cfg.n_layers, cfg.emb_sites, cfg.vocab, cfg.circle_rank) if cfg.circle_rank else None
        lrs = {k: cfg.lr for k in self.P}
        lrs["E"] = cfg.emb_lr
        self.opt = MaskedAdam({**self.P, "E": self.E}, lrs)
        self.hist = torch.full((N, cfg.history_cap, pop.T), -1, dtype=torch.long)
        self.hcount = np.zeros(N, dtype=np.int64)
        self.hptr = np.zeros(N, dtype=np.int64)
        self.seen = np.zeros(N, dtype=np.int64)     # utterances each person has contributed so far
        toks, _ = pop.utterances(np.repeat(np.arange(N), cfg.history))
        self.add_history(np.repeat(np.arange(N), cfg.history), toks)
        self.tsum = torch.zeros_like(self.E)       # sum of social targets since last training
        self.pending = torch.zeros(N)
        self.labels = np.zeros(N, dtype=np.int64)  # circle of each person
        self.recent = []                           # (seconds, same hidden group?) of recent chats
        self._reset_window()

    def _reset_window(self):
        """Training signals gathered between two evaluations, for the run log."""
        self._win = {"social": [], "lm": [], "anchor": [], "seconds": []}

    def add_history(self, owners, toks):
        toks = torch.as_tensor(toks)
        order = np.argsort(owners, kind="stable")
        owners, toks = owners[order], toks[order]
        first = np.r_[0, np.flatnonzero(np.diff(owners)) + 1]
        rank = np.arange(len(owners)) - np.repeat(first, np.diff(np.r_[first, len(owners)]))
        pos = (self.hptr[owners] + rank) % self.cfg.history_cap
        self.hist[owners, pos] = toks
        added = np.bincount(owners, minlength=len(self.hptr))
        self.hptr = (self.hptr + added) % self.cfg.history_cap
        self.hcount = np.minimum(self.hcount + added, self.cfg.history_cap)
        self.seen += added

    # ---- 1. matching ------------------------------------------------------
    def match(self):
        N, cfg, rng = self.cfg.n_people, self.cfg, self.rng
        avail = np.flatnonzero(rng.random(N) < cfg.p_available)
        rng.shuffle(avail)
        D = pairwise_dist(self.E).numpy() + rng.random((N, N)) * 1e-6
        free = np.zeros(N, dtype=bool)
        free[avail] = True
        pairs = []
        for i in avail:
            if not free[i]:
                continue
            free[i] = False
            if not free.any():
                break
            if rng.random() < cfg.explore:
                j = rng.choice(np.flatnonzero(free))
            else:
                j = np.where(free, D[i], np.inf).argmin()
            free[j] = False
            pairs.append((i, j))
        return np.array(pairs, dtype=np.int64).reshape(-1, 2)

    # ---- 3. social step ---------------------------------------------------
    def social_targets(self, pairs, seconds, turns):
        Ei, Ej = self.E[pairs[:, 0]].clone(), self.E[pairs[:, 1]].clone()
        if not self.cfg.social:
            return Ei, Ej
        Ei.requires_grad_(), Ej.requires_grad_()
        d = torch.sqrt(((Ei - Ej) ** 2).mean(1) + 1e-12)
        loss = social_loss(d, torch.as_tensor(seconds, dtype=torch.float32),
                           torch.as_tensor(turns, dtype=torch.float32), self.cfg).sum()
        self._win["social"].append(loss.item() / len(pairs))
        gi, gj = torch.autograd.grad(loss, [Ei, Ej])
        n = Ei[0].numel()
        return (Ei - self.cfg.social_lr * n * gi).detach(), (Ej - self.cfg.social_lr * n * gj).detach()

    # ---- 4. local training ------------------------------------------------
    def local_update(self, idx):
        cfg = self.cfg
        target = self.tsum[idx] / self.pending[idx].view(-1, 1)
        hc = torch.as_tensor(self.hcount[idx.numpy()], dtype=torch.float32)
        for _ in range(cfg.local_steps):
            pick = (torch.rand(len(idx), cfg.batch, generator=self.gen) * hc[:, None]).long()
            x = self.hist[idx[:, None], pick]
            Pa = {k: v[idx].requires_grad_() for k, v in self.P.items()}
            Ea = self.E[idx].requires_grad_()
            # Self loss: the person's own embedding must make the network say what they say.
            lm = nll(Pa, x, Ea[:, None]).mean(1)
            anchor = ((Ea - target) ** 2).mean(1)
            loss = (lm + cfg.anchor * anchor).sum()
            names = list(Pa) + ["E"]
            grads = torch.autograd.grad(loss, list(Pa.values()) + [Ea])
            self.opt.step(dict(zip(names, grads)), idx)
        self._win["lm"].append(lm.mean().item())
        self._win["anchor"].append(anchor.mean().item())
        self.tsum[idx] = 0
        self.pending[idx] = 0

    # ---- 5. circles and hierarchical averaging -----------------------------
    def average(self):
        self.labels = form_circles(self.E, self.cfg.circle_threshold)
        average_params(self.P, self.E, self.labels, self.cfg)
        if self.cmask is not None:
            average_circle_part(self.E, self.labels, self.cmask)

    # ---- run log -----------------------------------------------------------
    def train_stats(self):
        """Training signals averaged over the rounds since the last evaluation."""
        w, cfg = self._win, self.cfg
        mean = lambda v: float(np.mean(v)) if v else None
        sec = np.array(w["seconds"])
        hist = np.histogram(sec, bins=np.arange(0, 125, 5))[0] if len(sec) else np.zeros(24)
        return {"loss_social": mean(w["social"]), "loss_lm": mean(w["lm"]), "loss_anchor": mean(w["anchor"]),
                "frac_good": float((sec > cfg.good_seconds).mean()) if len(sec) else None,
                "sec_hist": hist.astype(int).tolist()}

    @torch.no_grad()
    def snapshot(self, prev=None):
        """2-D PCA of the embeddings, with circles (as the evaluator forms them) and their leaders."""
        E = self.E.reshape(self.E.shape[0], -1).numpy()
        X = E - E.mean(0)
        xy = X @ np.linalg.svd(X, full_matrices=False)[2][:2].T
        if prev is not None:  # keep axis signs stable between snapshots
            for k in range(2):
                if np.dot(xy[:, k], np.array(prev)[:, k]) < 0:
                    xy[:, k] *= -1
        labels = form_circles(self.E, self.cfg.circle_threshold)
        sizes = np.bincount(labels)
        order = np.argsort(-sizes, kind="stable")          # circle 0 is the largest
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        leaders = []
        for c in range(len(sizes)):
            members = np.flatnonzero(labels == c)
            cent = E[members].mean(0)
            leaders.append(int(members[np.linalg.norm(E[members] - cent, axis=1).argmin()]))
        return {"xy": np.round(xy, 4).tolist(), "circle": rank[labels].tolist(), "leaders": leaders}

    # ---- main loop ---------------------------------------------------------
    def run(self, evaluator=None, verbose=True, on_log=None, detail=False):
        """detail=True adds training signals and an embedding snapshot to every log entry;
        on_log(logs) is called after every evaluation, so a run can be watched while it trains."""
        cfg, logs, prev = self.cfg, [], None
        for r in range(1, cfg.rounds + 1):
            pairs = self.match()
            if len(pairs):
                conv = self.pop.converse(pairs, cfg.max_turns, cfg.sec_per_token)
                self.add_history(conv["owners"], conv["toks"])
                ti, tj = self.social_targets(pairs, conv["seconds"], conv["turns"])
                pi, pj = torch.as_tensor(pairs[:, 0]), torch.as_tensor(pairs[:, 1])
                self.tsum[pi] += ti
                self.tsum[pj] += tj
                self.pending[pi] += 1
                self.pending[pj] += 1
                self._win["seconds"].extend(np.asarray(conv["seconds"]).tolist())
                same = self.pop.groups[pairs[:, 0]] == self.pop.groups[pairs[:, 1]]
                self.recent = (self.recent + list(zip(conv["seconds"], same)))[-2000:]
                idx = torch.where(self.pending >= cfg.x_matches)[0]
                if len(idx):
                    self.local_update(idx)
            if cfg.averaging and r % cfg.avg_every == 0:
                self.average()
            if evaluator and (r % cfg.log_every == 0 or r == cfg.rounds):
                m = evaluator(self)
                m["round"] = r
                if verbose:
                    print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()), flush=True)
                if detail:
                    m.update(self.train_stats())
                    m["snapshot"] = self.snapshot(prev)
                    prev = m["snapshot"]["xy"]
                self._reset_window()
                logs.append(m)
                if on_log:
                    on_log(logs)
        return logs
