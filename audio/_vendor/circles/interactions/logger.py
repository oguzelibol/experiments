from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

from circles.contracts import Event, SatisfactionSignal, Session, from_dict, to_dict


class InteractionLogger(Protocol):
    def start_session(self, session: Session) -> None: ...
    def log_event(self, event: Event) -> Event: ...
    def log_signal(self, signal: SatisfactionSignal) -> None: ...
    def end_session(self, session_id: str) -> None: ...


@dataclass
class SessionRecord:
    session: Session
    events: list[Event] = field(default_factory=list)
    signals: list[SatisfactionSignal] = field(default_factory=list)


class JsonlInteractionLogger:
    """Append-only JSONL logger. Assigns ``seq`` to events. Thread-safe."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._paths: dict[str, Path] = {}
        self._seq: dict[str, int] = {}
        self._lock = threading.Lock()

    def _path(self, session: Session) -> Path:
        day = time.strftime("%Y-%m-%d", time.gmtime(session.started_at))
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{session.session_id}.jsonl"

    def _write(self, session_id: str, rtype: str, obj) -> None:
        path = self._paths[session_id]
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"type": rtype, "data": to_dict(obj)}, ensure_ascii=False) + "\n")

    def start_session(self, session: Session) -> None:
        with self._lock:
            self._paths[session.session_id] = self._path(session)
            self._seq[session.session_id] = 0
            self._write(session.session_id, "session", session)

    def log_event(self, event: Event) -> Event:
        with self._lock:
            self._seq[event.session_id] += 1
            event.seq = self._seq[event.session_id]
            self._write(event.session_id, "event", event)
        return event

    def log_signal(self, signal: SatisfactionSignal) -> None:
        with self._lock:
            self._write(signal.session_id, "signal", signal)

    def end_session(self, session_id: str) -> None:
        # Files stay registered: signals (e.g. a rating) may arrive after the session ends.
        pass


def read_sessions(root: str | Path) -> Iterator[SessionRecord]:
    """Read every logged session under ``root``, oldest day first."""
    for path in sorted(Path(root).glob("*/*.jsonl")):
        rec: SessionRecord | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["type"] == "session":
                rec = SessionRecord(session=from_dict(Session, row["data"]))
            elif rec is not None and row["type"] == "event":
                rec.events.append(from_dict(Event, row["data"]))
            elif rec is not None and row["type"] == "signal":
                rec.signals.append(from_dict(SatisfactionSignal, row["data"]))
        if rec is not None:
            yield rec
