"""Turn interaction logs into training data.

``export_moshi_finetune`` writes kyutai-labs/moshi-finetune's format: stereo wav with the
speaker being modelled on the LEFT channel and the other party on the RIGHT, a sibling .json
with word alignments ``{"alignments": [[word, [start, end], "SPEAKER_MAIN"|"SPEAKER_OTHER"]]}``,
and a manifest .jsonl of ``{"path", "duration"}``.

Every session is exported once per participant (channel swap), so one conversation trains
both sides (hypothesis H-A4). Output is grouped per person: ``out/<person_id>/manifest.jsonl``
feeds that person's adapter; concatenating all manifests feeds the shared/character model.
Humans are exported only with ``session.meta["consent"][person_id]["training"] == True``.
AI agents are always exported (they are our characters).

Word timings: utterance text is spread evenly over the utterance span. That is coarse; when
precision matters, run moshi-finetune's annotate.py (whisper word timestamps) on the export.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from circles.contracts import EventKind, Modality, ParticipantKind
from circles.interactions import SessionRecord, read_sessions

from .audio import SAMPLE_RATE, read_wav, resample, write_wav
from .recorder import BlobStore


def consented(rec: SessionRecord, person_id: str) -> bool:
    p = next(p for p in rec.session.participants if p.person_id == person_id)
    if p.kind == ParticipantKind.AGENT:
        return True
    return bool(rec.session.meta.get("consent", {}).get(person_id, {}).get("training", False))


def channel_audio(rec: SessionRecord, blobs: BlobStore, channel: int,
                  sr: int = SAMPLE_RATE) -> np.ndarray:
    chunks = [e for e in rec.events if e.kind == EventKind.MEDIA_CHUNK
              and e.payload["channel"] == channel]
    if not chunks:
        return np.zeros(0, np.float32)
    end = max(c.payload["offset_s"] + c.payload["duration_s"] for c in chunks)
    out = np.zeros(int(round(end * sr)), np.float32)
    for c in chunks:
        a, a_sr = read_wav(blobs.path(c.payload["blob_uri"]))
        a = resample(a[:, 0], a_sr, sr)
        i = int(round(c.payload["offset_s"] * sr))
        out[i:i + len(a)] = a[: len(out) - i]
    return out


def word_alignments(rec: SessionRecord, main_id: str) -> list:
    out = []
    for e in rec.events:
        if e.kind != EventKind.UTTERANCE or not e.payload.get("text"):
            continue
        words = e.payload["text"].split()
        s, t = e.payload["start_s"], e.payload["end_s"]
        step = (t - s) / max(1, len(words))
        label = "SPEAKER_MAIN" if e.speaker_id == main_id else "SPEAKER_OTHER"
        out += [[w, [round(s + i * step, 3), round(s + (i + 1) * step, 3)], label]
                for i, w in enumerate(words)]
    return sorted(out, key=lambda a: a[1][0])


def export_moshi_finetune(log_root: str | Path, blob_root: str | Path, out_dir: str | Path,
                          sr: int = SAMPLE_RATE) -> dict[str, int]:
    """Returns {person_id: number of items exported}."""
    blobs, out_dir = BlobStore(blob_root), Path(out_dir)
    counts: dict[str, int] = {}
    for rec in read_sessions(log_root):
        if rec.session.modality != Modality.AUDIO:
            continue
        chan = {e.speaker_id: e.payload["channel"] for e in rec.events if e.kind == EventKind.JOIN}
        audio = {pid: channel_audio(rec, blobs, c, sr) for pid, c in chan.items()}
        n = max((len(a) for a in audio.values()), default=0)
        if n == 0 or len(chan) != 2:
            continue
        for main in chan:
            if not consented(rec, main):
                continue
            other = next(p for p in chan if p != main)
            stereo = np.zeros((n, 2), np.float32)
            stereo[: len(audio[main]), 0] = audio[main]
            stereo[: len(audio[other]), 1] = audio[other]
            d = out_dir / main
            wav = d / f"{rec.session.session_id}.wav"
            write_wav(wav, stereo, sr)
            wav.with_suffix(".json").write_text(json.dumps(
                {"alignments": word_alignments(rec, main)}, ensure_ascii=False))
            with (d / "manifest.jsonl").open("a") as f:
                f.write(json.dumps({"path": str(wav.resolve()), "duration": n / sr}) + "\n")
            counts[main] = counts.get(main, 0) + 1
    return counts
