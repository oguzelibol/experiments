"""ConversationEngine for audio: drives one AI participant through a SpeechBackend.

Implements circles.modalities.base.ConversationEngine with ``stream`` (full duplex). ``respond``
returns None: audio engines are not turn-based. If a recorder is attached, both directions are
recorded, so AI-side sessions are logged exactly like human-human ones.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from circles.contracts import Event, Session
from circles.modalities.base import EngineTurn

from .audio import from_bytes, to_bytes
from .backends.base import SpeechBackend, Voice
from .recorder import AudioSessionRecorder


class AudioEngine:
    modality = "audio"

    def __init__(self, backend: SpeechBackend, recorder: AudioSessionRecorder | None = None):
        self.backend, self.recorder = backend, recorder
        self.session: Session | None = None
        self.speaker_id: str | None = None
        self.other_id: str | None = None

    async def open(self, session: Session, speaker_id: str, persona: Any) -> None:
        voice = persona if isinstance(persona, Voice) else Voice(
            voice_id=getattr(persona, "character_id", None) or speaker_id,
            role_prompt=getattr(persona, "prompt", "") or "")
        self.session, self.speaker_id = session, speaker_id
        other = session.other(speaker_id)
        self.other_id = other.person_id if other else None
        self.backend.reset(voice)

    async def respond(self, history: list[Event]) -> EngineTurn | None:
        return None

    def step(self, frame_in) -> Any:
        """Synchronous single step, for simulations. Returns the BackendStep."""
        out = self.backend.step(frame_in)
        if self.recorder is not None:
            if self.other_id:
                self.recorder.push(self.other_id, frame_in)
            self.recorder.push(self.speaker_id, out.audio, out.text)
        return out

    async def stream(self, frames_in: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
        async for data in frames_in:
            yield to_bytes(self.step(from_bytes(data)).audio)

    async def close(self) -> None:
        pass
