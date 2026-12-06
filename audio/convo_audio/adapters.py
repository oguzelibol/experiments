"""Per-person speech adapters = long-term person embeddings for the audio modality.

The adapter itself (moshi-finetune LoRA safetensors) lives on disk / object storage and is
referenced by ``PersonEmbedding.adapter_uri``. For matching, ``PersonEmbedding.vector`` is a
fixed random projection of the flattened personal LoRA factors (the B matrices). That is only
meaningful when everyone shares the same A (the circles "loraR" design, hypothesis H-A3);
with fully separate adapters use the adapter's effect on a probe set instead (to decide in A2).
Every update writes a new version; old versions are kept so A5 can compare N against N+1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from circles.contracts import PersonEmbedding, from_dict, now, to_dict

MATCH_DIM = 128
PROJECTION_SEED = 20261206  # fixed forever: changing it makes old vectors incomparable


def adapter_vector(b_mats: dict[str, np.ndarray], dim: int = MATCH_DIM) -> np.ndarray:
    """Flatten B factors in a stable (sorted-key) order and project to ``dim``."""
    flat = np.concatenate([np.asarray(b_mats[k], np.float32).ravel() for k in sorted(b_mats)])
    rng = np.random.default_rng(PROJECTION_SEED + flat.size)
    # Gaussian projection generated in blocks so it never needs the full matrix in memory.
    out = np.zeros(dim, np.float64)
    for start in range(0, flat.size, 65_536):
        block = flat[start:start + 65_536]
        out += rng.standard_normal((dim, block.size)).astype(np.float32) @ block
    return (out / np.sqrt(dim)).astype(np.float32)


class AdapterRegistry:
    """Versioned store of PersonEmbedding(kind="lora", modality="audio") records."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, person_id: str) -> Path:
        return self.root / person_id

    def latest(self, person_id: str) -> PersonEmbedding | None:
        files = sorted(self._dir(person_id).glob("v*.json"))
        if not files:
            return None
        return from_dict(PersonEmbedding, json.loads(files[-1].read_text()))

    def register(self, person_id: str, adapter_uri: str, base_model: str, rank: int,
                 b_mats: dict[str, np.ndarray] | None = None, n_observations: int = 0
                 ) -> PersonEmbedding:
        prev = self.latest(person_id)
        emb = PersonEmbedding(
            person_id=person_id, kind="lora", modality="audio",
            vector=adapter_vector(b_mats).astype(float).tolist() if b_mats else [],
            adapter_uri=adapter_uri, base_model=base_model, rank=rank,
            version=(prev.version + 1) if prev else 1, n_observations=n_observations,
            updated_at=now())
        d = self._dir(person_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"v{emb.version:05d}.json").write_text(json.dumps(to_dict(emb), indent=1))
        return emb

    def all_latest(self) -> list[PersonEmbedding]:
        out = []
        for d in sorted(p for p in self.root.glob("*") if p.is_dir()):
            e = self.latest(d.name)
            if e:
                out.append(e)
        return out


def finetune_config(person_id: str, manifest: str, run_dir: str, rank: int = 16,
                    base_repo: str = "kyutai/moshiko-pytorch-bf16", duration_sec: float = 100.0,
                    max_steps: int = 300, batch_size: int = 8, lr: float = 2e-6) -> str:
    """YAML for kyutai-labs/moshi-finetune training one person's adapter.

    Keys and defaults follow the repo's example/moshi_7B.yaml (read 2026-12-06; its lr 2e-6 is
    a starting point, tuned in A2). Rank 16 instead of the example's 128: one adapter per person
    must stay small, and circles found low ranks carry identity best.
    """
    lines = [
        f"# per-person speech adapter for {person_id}",
        "data:",
        "  eval_data: ''",
        "  shuffle: true",
        f"  train_data: '{manifest}'",
        f"moshi_paths:\n  hf_repo_id: '{base_repo}'",
        "full_finetuning: false",
        "lora:",
        "  enable: true",
        f"  rank: {rank}",
        "  scaling: 2.",
        "  ft_embed: false",
        "first_codebook_weight_multiplier: 100.",
        "text_padding_weight: .5",
        "save_adapters: true",
        f"duration_sec: {duration_sec}",
        f"batch_size: {batch_size}",
        f"max_steps: {max_steps}",
        "gradient_checkpointing: true",
        f"optim:\n  lr: {lr}\n  weight_decay: 0.1\n  pct_start: 0.05",
        "seed: 0",
        "log_freq: 10",
        "do_eval: false",
        "do_ckpt: true",
        f"ckpt_freq: {max_steps}",
        f"run_dir: '{run_dir}'",
    ]
    return "\n".join(lines) + "\n"
