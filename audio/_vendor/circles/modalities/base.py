from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol

from circles.contracts import Event, Session


@dataclass
class EngineTurn:
    """What an engine produced for one turn. ``payload`` follows the Event payload conventions
    of its modality (see circles.contracts.events)."""

    payload: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)  # model id, latency, tokens, ...


class ConversationEngine(Protocol):
    """Drives one AI participant in a session.

    Turn-based engines (text) implement ``respond``. Streaming, full-duplex engines (audio:
    speech-to-speech) implement ``stream``: frames in, frames out, at the same time. An engine
    may implement both. ``persona`` is the character or person the engine speaks as: an
    agents.Character today, a person's adapter (PersonEmbedding with adapter_uri) later.
    """

    modality: str

    async def open(self, session: Session, speaker_id: str, persona: Any) -> None: ...

    async def respond(self, history: list[Event]) -> EngineTurn | None: ...

    def stream(self, frames_in: AsyncIterator[bytes]) -> AsyncIterator[bytes]: ...

    async def close(self) -> None: ...
