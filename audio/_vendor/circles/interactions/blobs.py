"""Blob storage for media referenced from the log by ``blob://<key>`` URIs."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

PREFIX = "blob://"


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...   # returns the blob:// URI
    def get(self, uri: str) -> bytes: ...


class LocalBlobStore:
    """Files under a root directory. Swap for object storage (S3/GCS) behind the same protocol."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, uri: str) -> Path:
        if not uri.startswith(PREFIX):
            raise ValueError(f"not a blob uri: {uri}")
        key = uri[len(PREFIX):]
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"blob key escapes the store: {key}")
        return p

    def put(self, key: str, data: bytes) -> str:
        uri = PREFIX + key
        p = self.path(uri)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return uri

    def get(self, uri: str) -> bytes:
        return self.path(uri).read_bytes()
