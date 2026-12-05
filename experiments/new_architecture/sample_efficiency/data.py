"""Byte-level corpora and a deterministic token stream.

Everything is byte-level (vocab = 256) so that results are tokenizer-free and
loss converts directly to bits per byte (bpb = nats / ln 2).
"""
from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import torch

VOCAB_SIZE = 256

DEFAULT_CACHE = os.path.expanduser(os.environ.get("SE_DATA_DIR", "~/.cache/sample_efficiency"))

_SOURCES = {
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "enwik8": "http://mattmahoney.net/dc/enwik8.zip",
    # TinyStories validation split (~20 MB). Big enough for low-data regimes.
    "tinystories": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
}


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        f.write(r.read())
    os.replace(tmp, dest)


def load_corpus(name_or_path: str, cache_dir: str = DEFAULT_CACHE) -> np.ndarray:
    """Return a corpus as a uint8 array.

    `name_or_path` is either a known corpus name (tinyshakespeare, enwik8,
    tinystories) or a path to any local file, which is read as raw bytes.
    """
    if os.path.exists(name_or_path):
        with open(name_or_path, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8)
    if name_or_path not in _SOURCES:
        raise ValueError(f"unknown corpus {name_or_path!r}; known: {sorted(_SOURCES)} or a file path")
    url = _SOURCES[name_or_path]
    raw_path = os.path.join(cache_dir, name_or_path + ".bin")
    if not os.path.exists(raw_path):
        dl = os.path.join(cache_dir, os.path.basename(url))
        if not os.path.exists(dl):
            print(f"[data] downloading {url}")
            _download(url, dl)
        if dl.endswith(".zip"):
            with zipfile.ZipFile(dl) as z:
                data = z.read(z.namelist()[0])
        else:
            with open(dl, "rb") as f:
                data = f.read()
        with open(raw_path, "wb") as f:
            f.write(data)
    with open(raw_path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8)


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray


def split_corpus(data: np.ndarray, name: str = "", val_bytes: int | None = None) -> Split:
    """Train/val split. enwik8 uses the standard 90M/5M (val) boundary.
    Otherwise the last `val_bytes` (default: min(10%, 1 MB)) are held out."""
    if name == "enwik8" and len(data) >= 95_000_000:
        return Split(data[:90_000_000], data[90_000_000:95_000_000])
    if val_bytes is None:
        val_bytes = min(len(data) // 10, 1_000_000)
    return Split(data[:-val_bytes], data[-val_bytes:])


class TokenStream:
    """Deterministic stream of training batches.

    The training array is cut into non-overlapping windows of seq_len+1 bytes
    (each target byte belongs to exactly one window). Windows are visited in a
    seeded random order, so until the data runs out every target token the
    learner sees is new: tokens_seen == unique tokens seen.

    If `unique_limit` is set, only the first `unique_limit` tokens' worth of
    windows are used and the stream cycles over them (multi-epoch,
    data-constrained regime). Otherwise, if the budget exceeds the corpus the
    stream also wraps, and `unique_tokens` stops growing.
    """

    def __init__(self, train: np.ndarray, batch_size: int, seq_len: int, seed: int,
                 unique_limit: int | None = None, device: str = "cpu"):
        self.train = torch.from_numpy(train.astype(np.int64))
        self.B, self.T = batch_size, seq_len
        n_windows = (len(train) - 1) // seq_len
        if unique_limit is not None:
            n_windows = min(n_windows, max(1, unique_limit // seq_len))
        if n_windows < batch_size:
            raise ValueError("not enough data for one batch")
        self.n_windows = n_windows
        self.gen = torch.Generator().manual_seed(seed)
        self.device = device
        self._order = torch.randperm(n_windows, generator=self.gen)
        self._pos = 0
        self.tokens_seen = 0
        self.epoch = 0

    @property
    def unique_tokens(self) -> int:
        return min(self.tokens_seen, self.n_windows * self.T)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        idx, got = [], 0
        while got < self.B:
            if self._pos >= self.n_windows:
                self._order = torch.randperm(self.n_windows, generator=self.gen)
                self._pos = 0
                self.epoch += 1
            take = min(self.B - got, self.n_windows - self._pos)
            idx.append(self._order[self._pos:self._pos + take])
            self._pos += take
            got += take
        starts = torch.cat(idx) * self.T
        offs = torch.arange(self.T + 1)
        chunk = self.train[starts[:, None] + offs[None, :]]
        self.tokens_seen += self.B * self.T
        x, y = chunk[:, :-1], chunk[:, 1:]
        return x.to(self.device), y.to(self.device)


def val_batches(val: np.ndarray, seq_len: int, n_windows: int, batch_size: int,
                device: str = "cpu") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """A fixed, seed-independent set of evaluation windows spread evenly over
    the validation split. Same windows for every model and every seed."""
    v = torch.from_numpy(val.astype(np.int64))
    max_start = len(v) - seq_len - 1
    n_windows = min(n_windows, max_start // seq_len + 1)
    starts = torch.linspace(0, max_start, n_windows).long()
    offs = torch.arange(seq_len + 1)
    chunks = v[starts[:, None] + offs[None, :]]
    out = []
    for i in range(0, n_windows, batch_size):
        c = chunks[i:i + batch_size]
        out.append((c[:, :-1].to(device), c[:, 1:].to(device)))
    return out
