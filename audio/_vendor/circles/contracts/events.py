from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from .base import new_id, now


class Modality(str, enum.Enum):
    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"


class EventKind(str, enum.Enum):
    SESSION_START = "session_start"
    JOIN = "join"
    LEAVE = "leave"
    UTTERANCE = "utterance"   # one complete message (text) or one transcribed turn (audio)
    MEDIA_CHUNK = "media_chunk"  # raw audio/video frames; payload references a blob
    TYPING = "typing"
    SIGNAL = "signal"         # explicit feedback inside the session (rating, reaction)
    SESSION_END = "session_end"


@dataclass
class Event:
    """One thing that happened in a session. The interaction log is a sequence of these.

    Payload conventions (keep to these so every modality can be retrained from the same log):
    - text utterance:  {"text": str}
    - audio utterance: {"text": transcript | None, "blob_uri": str, "start_s": float,
                        "end_s": float, "channel": int}
    - media_chunk:     {"blob_uri": str, "offset_s": float, "duration_s": float,
                        "codec": str, "channel": int}
    - signal:          {"name": str, "value": float}
    - session_end:     {"reason": str, "ended_by": person_id | None}
    """

    session_id: str
    kind: EventKind
    speaker_id: str | None = None
    modality: Modality = Modality.TEXT
    payload: dict[str, Any] = field(default_factory=dict)
    seq: int = 0
    ts: float = field(default_factory=now)
    event_id: str = field(default_factory=lambda: new_id("evt"))
