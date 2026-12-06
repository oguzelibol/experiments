"""End-to-end mock call on CPU: a simulated human talks to an AI character.

Shows every module working together on the shared contracts:
session -> engine + recorder -> interaction log + blobs -> signals -> intent -> adapter
registry -> moshi-finetune export. Run from the repo root:  python -m audio.convo_audio.demo
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import FRAME_SAMPLES  # noqa: F401  (sets up the contracts path)
from circles.contracts import (Consent, Participant, ParticipantKind, Session, Modality,  # noqa: E402
                               to_dict)
from circles.interactions import JsonlInteractionLogger, LocalBlobStore, read_sessions  # noqa: E402

from .adapters import AdapterRegistry, finetune_config  # noqa: E402
from .backends import MockBackend, Voice  # noqa: E402
from .dataset import export_moshi_finetune  # noqa: E402
from .engine import AudioEngine  # noqa: E402
from .intent import HashingEncoder, IntentTracker  # noqa: E402
from .recorder import AudioSessionRecorder  # noqa: E402
from .signals import implicit_signals  # noqa: E402

HUMAN_LINES = ["i want to talk about hiking in the alps this summer",
               "which trails would you pick for a first trip",
               "nice and what about huts to sleep in"]


class SimulatedHuman:
    """Speaks a line (noise burst, 0.4 s per word), waits until the other side has spoken and
    gone quiet, then speaks the next line; says a short "mm" backchannel mid-reply."""

    def __init__(self, lines, rng):
        self.lines, self.rng, self.i, self.left, self.text = list(lines), rng, 0, 0, ""
        self.heard, self.quiet, self.other_frames, self.bc_done = False, 99, 0, False
        self._start_line()

    def _start_line(self):
        if self.i < len(self.lines):
            self.text = self.lines[self.i]
            self.left = 5 * len(self.text.split())
            self.i += 1

    def step(self, other_frame):
        loud = np.sqrt(np.mean(other_frame ** 2)) > 0.02
        self.heard |= loud
        self.quiet = 0 if loud else self.quiet + 1
        self.other_frames = self.other_frames + 1 if loud else 0
        if self.left == 0 and self.heard and self.quiet >= 6:
            self.heard, self.bc_done = False, False
            self._start_line()
        if self.left == 0 and self.other_frames == 8 and not self.bc_done:
            self.bc_done, self.left, self.text = True, 4, "mm"
        if self.left > 0:
            self.left -= 1
            return (0.1 * self.rng.standard_normal(FRAME_SAMPLES)).astype(np.float32)
        return (0.001 * self.rng.standard_normal(FRAME_SAMPLES)).astype(np.float32)

    @property
    def done(self):
        return self.i >= len(self.lines) and self.left == 0


def run(root: Path, seconds: float = 40.0) -> dict:
    rng = np.random.default_rng(0)
    human = Participant("person_alice", ParticipantKind.HUMAN, "Alice")
    agent = Participant("agent_guide", ParticipantKind.AGENT, "Guide", character_id="mountain_guide")
    session = Session([human, agent], modality=Modality.AUDIO,
                      consent={"person_alice": Consent(recording=True, training=True)})
    logger = JsonlInteractionLogger(root / "logs")
    recorder = AudioSessionRecorder(logger, LocalBlobStore(root / "blobs"), session,
                                    {"person_alice": 1, "agent_guide": 0})
    recorder.start()
    engine = AudioEngine(MockBackend(), recorder)
    import asyncio
    asyncio.run(engine.open(session, "agent_guide", Voice(
        "mountain_guide", role_prompt="the high route is great and huts book early")))

    sim = SimulatedHuman(HUMAN_LINES, rng)
    agent_frame = np.zeros(FRAME_SAMPLES, np.float32)
    quiet_after = 0
    for _ in range(int(seconds / 0.08)):
        human_frame = sim.step(agent_frame)
        agent_frame = engine.step(human_frame).audio
        quiet_after = quiet_after + 1 if sim.done else 0
        if quiet_after > 40:
            break
    # The human's transcript would come from an ASR or the model's own text stream; in the demo
    # we attach the scripted lines afterwards by logging them as intent input only.
    recorder.end(reason="hangup", ended_by="person_alice")

    rec = next(read_sessions(root / "logs"))
    signals = implicit_signals(rec)
    tracker = IntentTracker(HashingEncoder())
    for line in HUMAN_LINES:
        tracker.update("person_alice", line, ts=rec.session.started_at)
    intent = tracker.current("person_alice")

    counts = export_moshi_finetune(root / "logs", root / "blobs", root / "train")
    reg = AdapterRegistry(root / "adapters")
    fake_b = {"layer0.B": rng.standard_normal((4096, 16)) * 0.01}  # stands in for a trained one
    emb = reg.register("person_alice", "file://adapters/person_alice/v1.safetensors",
                       "kyutai/moshiko-pytorch-bf16", 16, fake_b, n_observations=1)
    cfg = finetune_config("person_alice", str(root / "train/person_alice/manifest.jsonl"),
                          str(root / "runs/person_alice"))
    (root / "person_alice.yaml").write_text(cfg)

    kinds = {}
    for e in rec.events:
        kinds[e.kind.value] = kinds.get(e.kind.value, 0) + 1
    return {
        "events": kinds,
        "utterances": [(e.speaker_id, round(e.payload["start_s"], 2), round(e.payload["end_s"], 2),
                        e.payload["text"]) for e in rec.events if e.kind.value == "utterance"],
        "signals": {f"{s.person_id}.{s.name}": round(s.value, 3) for s in signals},
        "intent": {"encoder": intent.encoder, "dim": len(intent.vector), "text": intent.text},
        "exported": counts,
        "embedding": {k: v for k, v in to_dict(emb).items() if k != "vector"} | {"dim": len(emb.vector)},
    }


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="audio_demo_"))
    print(json.dumps(run(out), indent=1, default=str))
    print(f"\nfiles under {out}")
