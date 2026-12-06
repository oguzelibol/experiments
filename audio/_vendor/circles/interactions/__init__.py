"""Interaction logging: every session, event, match decision and signal, for retraining.

Log format (schema v1), one directory per UTC day, one JSONL file per session:

    <root>/YYYY-MM-DD/<session_id>.jsonl

Each line is ``{"type": <record type>, "data": <contract dict>}``, in order:
    {"type": "session", "data": Session}             first line, includes the MatchDecision
    {"type": "event",   "data": Event}               zero or more
    {"type": "signal",  "data": SatisfactionSignal}  zero or more, may come after session_end
Media (audio/video) never goes inline: it is written to the blob store and referenced by
``blob_uri`` in the event payload.
"""

from .blobs import BlobStore, LocalBlobStore
from .logger import InteractionLogger, JsonlInteractionLogger, SessionRecord, read_sessions

__all__ = ["BlobStore", "LocalBlobStore", "InteractionLogger", "JsonlInteractionLogger", "SessionRecord", "read_sessions"]
