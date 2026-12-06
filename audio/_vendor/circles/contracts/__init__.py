"""Shared data contracts. Every module talks to every other module through these types only.

Rules:
- Plain dataclasses, standard library only, JSON-serialisable via ``to_dict`` / ``from_dict``.
- Additive changes only (new optional fields). A breaking change bumps ``SCHEMA_VERSION`` and
  gets an entry in docs/DECISIONS.md.
- Modalities (text, audio, video) share the same Session, Event, Person and Signal types; only
  ``Event.payload`` differs by modality.
"""

from .base import SCHEMA_VERSION, new_id, now, to_dict, from_dict
from .person import Participant, ParticipantKind, PersonEmbedding, IntentVector
from .events import Event, EventKind, Modality
from .session import Session, MatchDecision, CandidateScore, Consent
from .signals import SatisfactionSignal, SignalSource

__all__ = [
    "SCHEMA_VERSION", "new_id", "now", "to_dict", "from_dict",
    "Participant", "ParticipantKind", "PersonEmbedding", "IntentVector",
    "Event", "EventKind", "Modality",
    "Session", "MatchDecision", "CandidateScore", "Consent",
    "SatisfactionSignal", "SignalSource",
]
