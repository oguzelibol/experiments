from __future__ import annotations

import enum
from dataclasses import dataclass, field

from .base import now


class ParticipantKind(str, enum.Enum):
    HUMAN = "human"
    AGENT = "agent"


@dataclass
class Participant:
    """Someone in a session. AI agents are participants too, with ``character_id`` set."""

    person_id: str
    kind: ParticipantKind = ParticipantKind.HUMAN
    display_name: str = ""
    character_id: str | None = None


@dataclass
class PersonEmbedding:
    """Long-term representation of a person: everything they have said and done so far.

    The target representation is a per-person LoRA adapter on a shared model (decision D-004),
    stored outside the record and referenced by ``adapter_uri``. ``vector`` is a compact summary
    used for matching (for an adapter: e.g. the flattened personal half B_p, or a projection of
    it). Until adapters are trained, ``kind="profile_mean"`` is a running mean of the person's
    utterance embeddings, which keeps the matching code path identical.
    """

    person_id: str
    kind: str = "profile_mean"  # "profile_mean" | "lora"
    vector: list[float] = field(default_factory=list)
    adapter_uri: str | None = None
    base_model: str | None = None
    rank: int | None = None
    modality: str = "text"  # one embedding per modality is allowed; matching may combine them
    version: int = 0
    n_observations: int = 0
    updated_at: float = field(default_factory=now)


@dataclass
class IntentVector:
    """Short-term intent: what the person wants from a conversation right now.

    Computed from what they say when they arrive (and refreshed during a session). Decays; a
    vector older than ``ttl_seconds`` should not be used for matching.
    """

    person_id: str
    vector: list[float]
    text: str = ""
    encoder: str = ""
    computed_at: float = field(default_factory=now)
    ttl_seconds: float = 30 * 60
    source_session_id: str | None = None

    def is_fresh(self, at: float | None = None) -> bool:
        return ((at or now()) - self.computed_at) <= self.ttl_seconds
