from __future__ import annotations

import enum
from dataclasses import dataclass, field

from .base import now


class SignalSource(str, enum.Enum):
    EXPLICIT = "explicit"  # the person told us (rating, thumbs, "talk again?")
    IMPLICIT = "implicit"  # derived from behaviour (duration, balance, return visit)
    MODEL = "model"        # predicted by a model (e.g. sentiment of the closing messages)


@dataclass
class SatisfactionSignal:
    """One measurement of how good a conversation was for one person.

    ``name`` is free-form but should be registered in circles.signals.registry so that the
    reward function and dashboards know it. Values are raw (seconds, counts, 1-5 stars); the
    reward function normalises them.
    """

    session_id: str
    person_id: str
    name: str
    value: float
    source: SignalSource = SignalSource.IMPLICIT
    ts: float = field(default_factory=now)
