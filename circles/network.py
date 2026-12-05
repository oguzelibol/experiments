"""The circles training loop.

Each round:
  1. Match: every available person is paired with their nearest embedding,
     or, with probability `explore`, with a random person (often in another circle).
  2. Converse: the simulated people talk; we only observe the transcript and its length.
  3. Social step: a spring between the two embeddings. The conversation's duration sets
     the distance the pair *should* be at (long/good -> near, short/bad -> far). If they
     are closer than that they are pushed apart, if further they are pulled together.
     This gives each person a *target* embedding.
  4. Every `x_matches` conversations, a person's network and embedding are trained on
     their own utterances (imitation) plus ||e - e_target||^2, i.e. the gap between the
     new and the old embedding is a loss that is backpropagated into the network.
  5. Every `avg_every` rounds: re-form circles by clustering embeddings, average network
     weights within each circle, then circle leaders average across circles and pass the
     result back into their circle (hierarchical averaging). Embeddings are never averaged.
"""
from dataclasses import dataclass, field
import random
import numpy as np
import torch

from model import CircleLM, pad, replicate


@dataclass
class Config:
    n_people: int = 48
    n_groups: int = 4
    vocab: int = 32
    d: int = 48
    n_layers: int = 2
    rounds: int = 300
    history: int = 30           # previous chats each person starts with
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
    anchor: float = 5.0          # weight of ||e - e_target||^2
    x_matches: int = 2           # train after this many conversations
    local_steps: int = 4
    lr: float = 3e-3
    emb_lr: float = 3e-2
    averaging: bool = True
    avg_every: int = 10
    circle_threshold: float = 0.6   # in units of median embedding distance
    inner_mix: float = 1.0          # 1.0 = full average inside a circle
    outer_mix: float = 0.5          # leaders move halfway to the cross-circle mean
    seed: int = 0
    log_every: int = 25


def flat(e):
    return e.reshape(-1)


def emb_dist(a, b):
    diff = flat(a) - flat(b)
    return torch.sqrt((diff ** 2).mean() + 1e-12)


def target_distance(seconds, cfg):
    """Where a pair should sit given how long they talked."""
    goodness = torch.sigmoid(torch.tensor((seconds - cfg.good_seconds) / cfg.sharpness_seconds))
    return cfg.d_far - (cfg.d_far - cfg.d_near) * goodness


def social_loss(d, seconds, turns, cfg):
    if cfg.social_loss == "spring":
        d_star = target_distance(seconds, cfg)
        return cfg.k_pull * torch.relu(d - d_star) ** 2 + cfg.k_push * torch.relu(d_star - d) ** 2
    s = (turns - 1) / (cfg.max_turns - 1)          # first draft: 0 = short, 1 = long
    return s * d ** 2 + (1 - s) * torch.relu(cfg.margin - d) ** 2


class Agent:
    """One person's copy of the shared network plus their embedding."""

    def __init__(self, model, cfg):
        self.model = model
        self.emb = torch.nn.Parameter(model.neutral_embedding())
        self.opt = torch.optim.Adam([
            {"params": model.parameters(), "lr": cfg.lr},
            {"params": [self.emb], "lr": cfg.emb_lr},
        ])
        self.history = []        # this person's own past utterances
        self.targets = []        # target embeddings from social steps
        self.pending = 0


class CirclesNetwork:
    def __init__(self, pop, cfg: Config):
        self.pop, self.cfg = pop, cfg
        torch.manual_seed(cfg.seed)
        random.seed(cfg.seed)
        base = CircleLM(cfg.vocab, cfg.d, cfg.n_layers)
        self.agents = [Agent(m, cfg) for m in replicate(base, cfg.n_people)]
        for i, a in enumerate(self.agents):
            a.history = [pop.utterance(i) for _ in range(cfg.history)]
        self.circles = [list(range(cfg.n_people))]
        self.leaders = []
        self.conv_lengths = []
        self._reset_window()

    def _reset_window(self):
        self._win = {"social": [], "lm": [], "anchor": [], "seconds": [], "matched_near": []}

    # ---- embeddings -------------------------------------------------------
    def emb_matrix(self):
        return torch.stack([flat(a.emb.detach()) for a in self.agents])

    def distances(self):
        E = self.emb_matrix()
        return torch.cdist(E, E) / E.shape[1] ** 0.5

    # ---- 1. matching ------------------------------------------------------
    def match(self):
        avail = [i for i in range(self.cfg.n_people) if random.random() < self.cfg.p_available]
        random.shuffle(avail)
        D = self.distances() + torch.rand(self.cfg.n_people, self.cfg.n_people) * 1e-6
        free, pairs = set(avail), []
        for i in avail:
            if i not in free:
                continue
            free.discard(i)
            if not free:
                break
            cand = list(free)
            explore = random.random() < self.cfg.explore
            if explore:
                j = random.choice(cand)
            else:
                j = min(cand, key=lambda c: D[i, c].item())
            self._win["matched_near"].append(0.0 if explore else 1.0)
            free.discard(j)
            pairs.append((i, j))
        return pairs

    # ---- 3. social step ---------------------------------------------------
    def social_targets(self, i, j, turns, seconds):
        ei, ej = self.agents[i].emb.detach(), self.agents[j].emb.detach()
        if not self.cfg.social:
            return ei.clone(), ej.clone()
        ei_, ej_ = ei.clone().requires_grad_(), ej.clone().requires_grad_()
        loss = social_loss(emb_dist(ei_, ej_), seconds, turns, self.cfg)
        self._win["social"].append(loss.item())
        gi, gj = torch.autograd.grad(loss, [ei_, ej_])
        n = ei.numel()
        return ei - self.cfg.social_lr * n * gi, ej - self.cfg.social_lr * n * gj

    # ---- 4. local training ------------------------------------------------
    def local_update(self, a: Agent):
        cfg = self.cfg
        target = torch.stack(a.targets).mean(0)
        for _ in range(cfg.local_steps):
            batch = pad(random.sample(a.history, min(32, len(a.history))))
            # Self loss: the person's own embedding must make the network say what they say.
            lm = a.model.nll(batch, a.emb)
            anchor = ((a.emb - target) ** 2).mean()
            loss = lm + cfg.anchor * anchor
            a.opt.zero_grad()
            loss.backward()
            a.opt.step()
        self._win["lm"].append(lm.item())
        self._win["anchor"].append(anchor.item())
        a.targets, a.pending = [], 0

    # ---- 5. circles and hierarchical averaging -----------------------------
    def form_circles(self):
        """Single-linkage clustering of embeddings with a distance threshold, so circle
        sizes vary. Returns a list of circles (lists of person indices)."""
        D = self.distances().numpy()
        off = D[~np.eye(len(D), dtype=bool)]
        thr = self.cfg.circle_threshold * (np.median(off) + 1e-9)
        parent = list(range(len(D)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                if D[i, j] < thr:
                    parent[find(i)] = find(j)
        groups = {}
        for i in range(len(D)):
            groups.setdefault(find(i), []).append(i)
        return list(groups.values())

    @torch.no_grad()
    def average(self):
        self.circles = self.form_circles()
        cfg = self.cfg
        leaders = []
        for circle in self.circles:
            params = [list(self.agents[i].model.parameters()) for i in circle]
            for ps in zip(*params):
                mean = torch.stack([p.data for p in ps]).mean(0)
                for p in ps:
                    p.data.lerp_(mean, cfg.inner_mix)
            centroid = self.emb_matrix()[circle].mean(0)
            leaders.append(min(circle, key=lambda i: torch.norm(flat(self.agents[i].emb.detach()) - centroid).item()))
        self.leaders = leaders
        if len(leaders) > 1:
            lparams = [list(self.agents[i].model.parameters()) for i in leaders]
            gmeans = [torch.stack([p.data for p in ps]).mean(0) for ps in zip(*lparams)]
            for circle in self.circles:
                for i in circle:  # leader brings the cross-circle signal back to its circle
                    for p, g in zip(self.agents[i].model.parameters(), gmeans):
                        p.data.lerp_(g, cfg.outer_mix)

    # ---- main loop ---------------------------------------------------------
    def train_stats(self):
        """Training signals averaged over the rounds since the last log."""
        w, cfg = self._win, self.cfg
        mean = lambda v: float(np.mean(v)) if v else None
        sec = np.array(w["seconds"])
        hist, _ = np.histogram(sec, bins=np.arange(0, 125, 5)) if len(sec) else (np.zeros(24), None)
        return {"loss_social": mean(w["social"]), "loss_lm": mean(w["lm"]), "loss_anchor": mean(w["anchor"]),
                "frac_good": float((sec > cfg.good_seconds).mean()) if len(sec) else None,
                "frac_near_match": mean(w["matched_near"]), "n_conv": int(len(sec)),
                "sec_hist": hist.astype(int).tolist()}

    def snapshot(self, prev=None):
        """2-D PCA of the embeddings plus circle membership, for the dashboard."""
        E = self.emb_matrix().numpy()
        X = E - E.mean(0)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        xy = X @ Vt[:2].T
        if prev is not None:  # keep axis signs stable between snapshots
            for k in range(2):
                if np.dot(xy[:, k], np.array(prev)[:, k]) < 0:
                    xy[:, k] *= -1
        circle_of = [0] * len(E)
        for c, members in enumerate(sorted(self.circles, key=len, reverse=True)):
            for i in members:
                circle_of[i] = c
        return {"xy": np.round(xy, 4).tolist(), "circle": circle_of,
                "leaders": [int(i) for i in self.leaders],
                "circle_sizes": sorted([len(c) for c in self.circles], reverse=True),
                "emb_norm_dev": float(np.sqrt(((E - 1) ** 2).mean()))}

    def run(self, evaluator=None, on_log=None):
        """on_log(logs) is called after every evaluation, so a run can be watched live."""
        cfg, logs, prev = self.cfg, [], None
        for r in range(1, cfg.rounds + 1):
            for i, j in self.match():
                turns, ui, uj = self.pop.converse(i, j, cfg.max_turns)
                seconds = cfg.sec_per_token * sum(len(u) - 2 for u in ui + uj)
                self.conv_lengths.append((i, j, seconds))
                self._win["seconds"].append(seconds)
                ti, tj = self.social_targets(i, j, turns, seconds)
                for k, utts, t in ((i, ui, ti), (j, uj, tj)):
                    a = self.agents[k]
                    a.history.extend(utts)
                    a.history = a.history[-300:]
                    a.targets.append(t)
                    a.pending += 1
                    if a.pending >= cfg.x_matches:
                        self.local_update(a)
            if cfg.averaging and r % cfg.avg_every == 0:
                self.average()
            if evaluator and (r % cfg.log_every == 0 or r == cfg.rounds):
                m = evaluator(self)
                m["round"] = r
                print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()), flush=True)
                m.update(self.train_stats())
                m["snapshot"] = self.snapshot(prev)
                prev = m["snapshot"]["xy"]
                self._reset_window()
                logs.append(m)
                if on_log:
                    on_log(logs)
        return logs
