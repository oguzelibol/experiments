"""Modalities: how a conversation is carried (text now; audio next; video later).

A modality supplies a ``ConversationEngine`` for AI participants, and optionally an encoder
that turns raw input into utterances for the embeddings module. Everything else (matching,
logging, signals, sessions) is modality-independent and works on circles.contracts types.
"""

from .base import ConversationEngine, EngineTurn

__all__ = ["ConversationEngine", "EngineTurn"]
