"""Moshi / PersonaPlex backend. NOT RUN YET: needs a GPU and `pip install moshi` (stage A1).

Written against the public `moshi` package streaming API (Mimi codec + LMGen). Each call to
``step`` encodes 80 ms of the other party with Mimi, advances the LM one step and decodes the
model's own 80 ms. A1 checks this against the installed version, adds PersonaPlex's voice and
role prompts (its repo ships its own server; we wrap the same calls), and loads per-person
LoRA adapters saved by moshi-finetune (``save_adapters: true``).
"""

from __future__ import annotations

import numpy as np

from .base import BackendStep, Voice

HF_REPOS = {
    "moshi": "kyutai/moshiko-pytorch-bf16",
    "personaplex": "nvidia/personaplex-7b-v1",  # gated: accept the license, set HF_TOKEN
}


class MoshiBackend:
    def __init__(self, variant: str = "moshi", device: str = "cuda", temp: float = 0.8,
                 temp_text: float = 0.7, hf_repo: str | None = None):
        import torch  # noqa: F401
        from moshi.models import LMGen, loaders

        self.name = variant
        self.device = device
        repo = hf_repo or HF_REPOS[variant]
        info = loaders.CheckpointInfo.from_hf_repo(repo)
        self.mimi = info.get_mimi(device=device)
        self.text_tokenizer = info.get_text_tokenizer()
        self.lm = info.get_moshi(device=device)
        self.lm_gen = LMGen(self.lm, temp=temp, temp_text=temp_text)
        self._ctx = None
        self.voice: Voice | None = None

    def reset(self, voice: Voice) -> None:
        if self._ctx is not None:
            for c in reversed(self._ctx):
                c.__exit__(None, None, None)
        if voice.adapter_path:
            self._load_adapter(voice.adapter_path)
        # TODO(A1): PersonaPlex voice_prompt / role_prompt conditioning.
        self._ctx = [self.mimi.streaming(1), self.lm_gen.streaming(1)]
        for c in self._ctx:
            c.__enter__()
        self.voice = voice

    def _load_adapter(self, path: str) -> None:
        # TODO(A1): moshi-finetune saves LoRA adapters as safetensors; load into the LoRA
        # linears (moshi.modules.lora) and swap per session. Multi-LoRA batching comes later.
        raise NotImplementedError("per-person adapter loading is stage A1/A2")

    def step(self, frame_in: np.ndarray) -> BackendStep:
        import torch

        x = torch.from_numpy(np.asarray(frame_in, np.float32)).to(self.device)[None, None]
        with torch.no_grad():
            codes = self.mimi.encode(x)
            tokens = self.lm_gen.step(codes)
            if tokens is None:  # model warm-up delay
                return BackendStep(np.zeros(len(frame_in), np.float32), "")
            audio = self.mimi.decode(tokens[:, 1:])[0, 0].float().cpu().numpy()
            tid = int(tokens[0, 0, 0])
        text = ""
        if tid not in (0, 3):  # 0 = pad, 3 = epad in Moshi's text stream
            text = self.text_tokenizer.id_to_piece(tid).replace("▁", " ")
        return BackendStep(audio.astype(np.float32), text)
