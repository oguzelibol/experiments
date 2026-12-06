"""Audio constants and helpers. Internally audio is mono float32 numpy at 24 kHz in 80 ms frames,
which is Moshi/Mimi's native rate and frame (12.5 Hz). On the wire (ConversationEngine.stream)
a frame is the raw bytes of that float32 array."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 1_920  # 80 ms


def to_bytes(frame: np.ndarray) -> bytes:
    return np.asarray(frame, dtype=np.float32).tobytes()


def from_bytes(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resampler; good enough for logs. Use a proper one for training."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    t_out = np.linspace(0, len(x) - 1, n_out)
    return np.interp(t_out, np.arange(len(x)), x).astype(np.float32)


def wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Mono (n,) or multi-channel (n, c) float audio as 16-bit PCM wav bytes."""
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    pcm = (np.clip(a, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(wav_bytes(audio, sr))


def read_wav(src: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Path or wav bytes -> (audio (n, c) float32, sample_rate)."""
    f = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    with wave.open(f, "rb") as w:
        c, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
        pcm = np.frombuffer(w.readframes(n), dtype="<i2")
    return (pcm.reshape(-1, c).astype(np.float32) / 32767), sr


def rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
