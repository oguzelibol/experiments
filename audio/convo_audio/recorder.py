"""Records a live audio session into the shared interaction log.

Audio never goes inline in the log (platform rule): it goes to a blob store and the log keeps
``media_chunk`` events (continuous audio per channel, for retraining) and ``utterance`` events
(one per detected speech segment, with transcript when known, for intent, signals and
browsing). Time is the frame clock: frame i covers [i * 0.08, (i + 1) * 0.08) seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from circles.contracts import Event, EventKind, Modality, Session
from circles.interactions import InteractionLogger

from .audio import FRAME_SAMPLES, SAMPLE_RATE, rms, write_wav

FRAME_S = FRAME_SAMPLES / SAMPLE_RATE


class BlobStore:
    """Local-disk blob store. ``blob://<key>`` URIs; swap for S3/GCS with the same two methods."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put_wav(self, key: str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> str:
        write_wav(self.root / key, audio, sr)
        return f"blob://{key}"

    def path(self, uri: str) -> Path:
        assert uri.startswith("blob://"), uri
        return self.root / uri[len("blob://"):]


@dataclass
class _Channel:
    person_id: str
    index: int
    chunk: list = field(default_factory=list)
    chunk_start: int = 0
    seg: list = field(default_factory=list)
    seg_start: int | None = None
    seg_text: list = field(default_factory=list)
    quiet: int = 0


class AudioSessionRecorder:
    """Push one frame per channel per tick; utterances are cut with an energy VAD.

    ``threshold`` is RMS; ``hang_frames`` quiet frames end an utterance. A real deployment
    replaces the VAD with the model's own turn signals or a neural VAD; the log format stays.
    """

    def __init__(self, logger: InteractionLogger, blobs: BlobStore, session: Session,
                 channels: dict[str, int], chunk_seconds: float = 10.0, threshold: float = 0.02,
                 hang_frames: int = 3, min_frames: int = 2):
        self.logger, self.blobs, self.session = logger, blobs, session
        self.ch = {pid: _Channel(pid, idx) for pid, idx in channels.items()}
        self.chunk_frames = max(1, int(round(chunk_seconds / FRAME_S)))
        self.threshold, self.hang, self.min_frames = threshold, hang_frames, min_frames
        self.frame = {pid: 0 for pid in channels}
        self.started = False

    def start(self) -> None:
        self.logger.start_session(self.session)
        self._event(EventKind.SESSION_START, None, {})
        for p in self.session.participants:
            self._event(EventKind.JOIN, p.person_id, {"channel": self.ch[p.person_id].index})
        self.started = True

    def _event(self, kind: EventKind, speaker: str | None, payload: dict) -> Event:
        return self.logger.log_event(Event(self.session.session_id, kind, speaker, Modality.AUDIO,
                                           payload))

    def push(self, person_id: str, frame: np.ndarray, text: str = "") -> None:
        c, i = self.ch[person_id], self.frame[person_id]
        c.chunk.append(frame)
        if len(c.chunk) >= self.chunk_frames:
            self._flush_chunk(c)
        loud = rms(frame) > self.threshold
        if loud or (c.seg_start is not None and c.quiet < self.hang):
            if c.seg_start is None:
                c.seg_start = i
            c.seg.append(frame)
            c.quiet = 0 if loud else c.quiet + 1
        elif c.seg_start is not None:
            self._flush_utterance(c)
        if text and c.seg_start is not None:
            c.seg_text.append(text)
        self.frame[person_id] = i + 1

    def _flush_chunk(self, c: _Channel) -> None:
        if not c.chunk:
            return
        audio = np.concatenate(c.chunk)
        key = f"{self.session.session_id}/ch{c.index}_{c.chunk_start:07d}.wav"
        uri = self.blobs.put_wav(key, audio)
        self._event(EventKind.MEDIA_CHUNK, c.person_id, {
            "blob_uri": uri, "offset_s": c.chunk_start * FRAME_S,
            "duration_s": len(audio) / SAMPLE_RATE, "codec": "pcm_s16le_24k", "channel": c.index})
        c.chunk_start += len(c.chunk)
        c.chunk = []

    def _flush_utterance(self, c: _Channel) -> None:
        n_speech = len(c.seg) - c.quiet  # drop trailing hang frames
        if n_speech >= self.min_frames:
            audio = np.concatenate(c.seg[:n_speech])
            key = f"{self.session.session_id}/utt_ch{c.index}_{c.seg_start:07d}.wav"
            text = "".join(c.seg_text).strip() or None
            self._event(EventKind.UTTERANCE, c.person_id, {
                "text": text, "blob_uri": self.blobs.put_wav(key, audio),
                "start_s": c.seg_start * FRAME_S, "end_s": (c.seg_start + n_speech) * FRAME_S,
                "channel": c.index})
        c.seg, c.seg_start, c.seg_text, c.quiet = [], None, [], 0

    def signal(self, person_id: str, name: str, value: float) -> None:
        """Explicit in-session feedback (rating, reaction)."""
        self._event(EventKind.SIGNAL, person_id, {"name": name, "value": value})

    def end(self, reason: str = "hangup", ended_by: str | None = None) -> None:
        for c in self.ch.values():
            if c.seg_start is not None:
                self._flush_utterance(c)
            self._flush_chunk(c)
        if ended_by:
            self._event(EventKind.LEAVE, ended_by, {})
        self._event(EventKind.SESSION_END, None, {"reason": reason, "ended_by": ended_by})
        self.logger.end_session(self.session.session_id)
