from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Voice:
    """Who the backend speaks as.

    - An AI character: ``role_prompt`` (text) + ``voice_prompt`` (a PersonaPlex voice embedding
      file or a reference clip, depending on the backend).
    - A person (their "embedding talking for them"): ``adapter_path`` = their LoRA adapter,
      used only when that person allowed it.
    """

    voice_id: str
    role_prompt: str = ""
    voice_prompt: str | None = None
    adapter_path: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class BackendStep:
    audio: np.ndarray  # (FRAME_SAMPLES,) float32
    text: str = ""     # text the model emitted during this step, may be ""


class SpeechBackend(Protocol):
    name: str

    def reset(self, voice: Voice) -> None:
        """Start a new conversation as ``voice``. Loads/activates the adapter if any."""

    def step(self, frame_in: np.ndarray) -> BackendStep:
        """Consume 80 ms of the other party, produce 80 ms of own audio."""
