"""Speech backends: the only place that knows about a specific model.

A backend is a full-duplex frame stepper. Every 80 ms it receives one frame of the other
party's audio and returns one frame of its own audio plus any text it produced in that step
(Moshi-family models emit their own transcript, the "inner monologue", for free).
Swapping Moshi for PersonaPlex, Haru-4B or anything else is a new file here and nothing else.
"""

from .base import BackendStep, SpeechBackend, Voice
from .mock import MockBackend

__all__ = ["BackendStep", "SpeechBackend", "Voice", "MockBackend", "get_backend"]


def get_backend(name: str, **kwargs) -> SpeechBackend:
    if name == "mock":
        return MockBackend(**kwargs)
    if name in ("moshi", "personaplex"):
        from .moshi_backend import MoshiBackend  # heavy imports only when asked for

        return MoshiBackend(variant=name, **kwargs)
    raise ValueError(f"unknown backend {name!r}")
