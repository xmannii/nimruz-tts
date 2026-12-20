"""Deterministic lightweight mock TTS backend for unit/integration tests and CI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from nimruz_tts.api.backends.base import SAMPLE_RATE, SCHEDULES, STYLES, SynthesisResult, TTSBackend


class MockTTSBackend(TTSBackend):
    """Generates clean deterministic 48 kHz sine-wave audio chunks with zero model weights."""

    backend_name = "mock"
    device = "cpu"
    sample_rate = SAMPLE_RATE

    def __init__(self, voices: Optional[List[str]] = None) -> None:
        self._voices: Dict[str, float] = {}
        voice_list = voices or ["pashmak-female", "pashmak-male"]
        for i, vid in enumerate(voice_list):
            self._voices[vid] = 220.0 + i * 55.0

    def list_voice_ids(self) -> List[str]:
        return list(self._voices.keys())

    def reload_voices(self, voices_path: Path) -> List[str]:
        return self.list_voice_ids()

    def _validate(self, text: str, voice: str, style: str, schedule: str) -> None:
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        if voice not in self._voices:
            raise KeyError(f"Unknown voice {voice!r}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}")

    def stream(
        self,
        text: str,
        voice: str,
        style: str = "normal",
        steps: int = 8,
        seed: int = 697,
        schedule: str = "cosine125_180",
        chunk_patches: int = 2,
    ) -> Iterator[np.ndarray]:
        self._validate(text, voice, style, schedule)
        freq = self._voices[voice]
        chunk_samples = int(chunk_patches * 4 * (self.sample_rate // 25))  # 2 patches = 15,360 samples = 320 ms
        n_chunks = max(2, min(6, len(text) // 25 + 2))
        phase = 0.0
        for idx in range(n_chunks):
            t = (np.arange(chunk_samples, dtype=np.float32) + phase) / self.sample_rate
            phase += chunk_samples
            env = 0.25 * np.sin(2.0 * np.pi * freq * t)
            if idx == 0:
                fade = np.linspace(0.0, 1.0, min(480, chunk_samples), dtype=np.float32)
                env[: len(fade)] *= fade
            if idx == n_chunks - 1:
                fade = np.linspace(1.0, 0.0, min(480, chunk_samples), dtype=np.float32)
                env[-len(fade) :] *= fade
            yield env.astype(np.float32)

    def synthesize(
        self,
        text: str,
        voice: str,
        style: str = "normal",
        steps: int = 16,
        best_of: int = 2,
        seed: int = 697,
        schedule: str = "cosine125_180",
        master: bool = True,
        voip_conditioning: bool = False,
    ) -> SynthesisResult:
        t0 = time.perf_counter()
        chunks = list(self.stream(text, voice, style=style, steps=steps, seed=seed, schedule=schedule))
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        elapsed = time.perf_counter() - t0
        return SynthesisResult(
            audio=wav,
            sample_rate=self.sample_rate,
            duration_s=len(wav) / self.sample_rate,
            elapsed_s=elapsed,
            ttfa_s=elapsed,
        )
