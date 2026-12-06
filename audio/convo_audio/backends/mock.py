from __future__ import annotations

import numpy as np

from ..audio import FRAME_SAMPLES, SAMPLE_RATE, rms
from .base import BackendStep, Voice


class MockBackend:
    """CPU stand-in with real full-duplex behaviour, for tests and the demo.

    It listens; once the other side has been quiet for ``wait_frames`` frames after speaking,
    it "speaks" a tone burst of ``turn_frames`` frames (pitch set by the voice) and emits one
    word of its role prompt per frame of speech. Short sounds from the other side while it
    speaks are backchannels and ignored; ``yield_frames`` loud frames in a row make it yield.
    """

    name = "mock"

    def __init__(self, wait_frames: int = 4, turn_frames: int = 20, threshold: float = 0.02,
                 yield_frames: int = 6, seed: int = 0):
        self.wait_frames, self.turn_frames, self.threshold = wait_frames, turn_frames, threshold
        self.yield_frames = yield_frames
        self.rng = np.random.default_rng(seed)
        self.reset(Voice("mock"))

    def reset(self, voice: Voice) -> None:
        self.voice = voice
        self.pitch = 120.0 + (abs(hash(voice.voice_id)) % 200)
        self.words = (voice.role_prompt or "hello there").split()
        self.heard_speech, self.quiet, self.speaking_left, self.t, self.w = False, 0, 0, 0, 0
        self.loud_run = 0

    def step(self, frame_in: np.ndarray) -> BackendStep:
        loud = rms(frame_in) > self.threshold
        self.loud_run = self.loud_run + 1 if loud else 0
        if loud and self.speaking_left > 0 and self.loud_run < self.yield_frames:
            pass  # backchannel: keep talking, don't treat it as a new turn
        elif loud:
            self.heard_speech, self.quiet = True, 0
            self.speaking_left = 0  # interrupted (or other side's turn): yield the floor
        else:
            self.quiet += 1
        if self.speaking_left == 0 and self.heard_speech and self.quiet >= self.wait_frames:
            self.speaking_left, self.heard_speech = self.turn_frames, False
        n = np.arange(FRAME_SAMPLES) + self.t * FRAME_SAMPLES
        self.t += 1
        if self.speaking_left > 0:
            self.speaking_left -= 1
            audio = 0.2 * np.sin(2 * np.pi * self.pitch * n / SAMPLE_RATE)
            word = self.words[self.w % len(self.words)]
            self.w += 1
            return BackendStep(audio.astype(np.float32), word + " ")
        noise = 0.001 * self.rng.standard_normal(FRAME_SAMPLES)
        return BackendStep(noise.astype(np.float32), "")
