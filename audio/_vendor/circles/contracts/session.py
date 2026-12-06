from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import SCHEMA_VERSION, new_id, now
from .events import Modality
from .person import Participant


@dataclass
class CandidateScore:
    """How one candidate scored for a seeker. Logged for every candidate considered, so the
    matching policy can be trained and evaluated off-policy later."""

    candidate_id: str
    total: float
    components: dict[str, float] = field(default_factory=dict)  # e.g. intent, long_term, prior


@dataclass
class MatchDecision:
    seeker_id: str
    chosen_id: str
    policy: str
    scores: list[CandidateScore] = field(default_factory=list)
    explored: bool = False          # True when the choice was a random exploration
    propensity: float = 1.0         # probability the policy had of making this choice
    decided_at: float = field(default_factory=now)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Consent:
    recording: bool = False  # may we keep the raw media (audio/video)?
    training: bool = False   # may we train models on this person's data?


@dataclass
class Session:
    participants: list[Participant]
    modality: Modality = Modality.TEXT
    session_id: str = field(default_factory=lambda: new_id("ses"))
    match: MatchDecision | None = None
    started_at: float = field(default_factory=now)
    ended_at: float | None = None
    schema_version: int = SCHEMA_VERSION
    # person_id -> Consent. Exporters must skip a human without training consent.
    consent: dict[str, Consent] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def other(self, person_id: str) -> Participant | None:
        for p in self.participants:
            if p.person_id != person_id:
                return p
        return None
