"""Short-term intent embedding: what a person wants to talk about right now.

An exponentially decayed mean of the embeddings of their recent utterances. The encoder is
pluggable: utterance text (the speech model's own transcript) through any text encoder now; an
audio encoder (prosody, mood) can be added and concatenated later. The output is the platform's
IntentVector, so the matcher treats text-track and audio-track intents the same way, provided
both use the same encoder name.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np
from circles.contracts import IntentVector, now


class TextEncoder(Protocol):
    name: str
    dim: int

    def encode(self, text: str) -> np.ndarray: ...


class HashingEncoder:
    """Dependency-free bag-of-words hashing encoder, for tests and the demo. Replace with the
    text track's sentence encoder (same ``name`` on both tracks)."""

    def __init__(self, dim: int = 256):
        self.dim, self.name = dim, f"hashing-bow-{dim}"

    def encode(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        for w in re.findall(r"[a-z0-9']+", text.lower()):
            h = int.from_bytes(hashlib.md5(w.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        n = np.linalg.norm(v)
        return v / n if n else v


class IntentTracker:
    def __init__(self, encoder: TextEncoder, half_life_s: float = 120.0,
                 ttl_seconds: float = 30 * 60):
        self.encoder, self.half_life_s, self.ttl = encoder, half_life_s, ttl_seconds
        self._state: dict[str, tuple[np.ndarray, float, float, list[str], str | None]] = {}

    def update(self, person_id: str, text: str, ts: float | None = None,
               session_id: str | None = None) -> None:
        if not text or not text.strip():
            return
        ts = now() if ts is None else ts
        x = self.encoder.encode(text)
        if person_id in self._state:
            s, w, t0, recent, _ = self._state[person_id]
            decay = math.pow(0.5, max(0.0, ts - t0) / self.half_life_s)
            s, w = s * decay + x, w * decay + 1.0
            recent = (recent + [text])[-5:]
        else:
            s, w, recent = x.copy(), 1.0, [text]
        self._state[person_id] = (s, w, ts, recent, session_id)

    def current(self, person_id: str) -> IntentVector | None:
        if person_id not in self._state:
            return None
        s, w, ts, recent, sid = self._state[person_id]
        v = s / w
        n = np.linalg.norm(v)
        v = v / n if n else v
        return IntentVector(person_id, v.astype(float).tolist(), text=" | ".join(recent),
                            encoder=self.encoder.name, computed_at=ts, ttl_seconds=self.ttl,
                            source_session_id=sid)
