"""Pluggable TTS inference backends (Apple Silicon MLX, 8 GB RTX PyTorch, Mock)."""

from __future__ import annotations

import platform
from typing import TYPE_CHECKING

from nimruz_tts.api.backends.base import (
    SAMPLE_RATE,
    SCHEDULES,
    STYLES,
    SynthesisResult,
    TTSBackend,
)
from nimruz_tts.api.backends.mock_backend import MockTTSBackend

if TYPE_CHECKING:
    from nimruz_tts.api.config import APISettings


def create_backend(settings: "APISettings") -> TTSBackend:
    """Instantiate the configured backend (`auto` prefers MLX on Apple Silicon, else PyTorch)."""
    kind = settings.backend
    if kind == "mock":
        return MockTTSBackend()

    if kind == "auto":
        is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
        if is_apple_silicon:
            try:
                import mlx.core  # noqa: F401

                kind = "mlx"
            except ImportError:
                kind = "torch"
        else:
            kind = "torch"

    if kind == "mlx":
        from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend

        return MLXTTSBackend(
            weights_dir=settings.weights_dir,
            voices_path=settings.voices_path,
        )

    if kind == "torch":
        from nimruz_tts.api.backends.torch_backend import TorchTTSBackend

        return TorchTTSBackend(
            weights_dir=settings.weights_dir,
            voices_path=settings.voices_path,
            device=settings.torch_device,
            dtype=settings.torch_dtype,
            compile_mode=settings.torch_compile,
        )

    raise ValueError(f"Unknown backend: {kind!r}")


__all__ = [
    "MockTTSBackend",
    "SAMPLE_RATE",
    "SCHEDULES",
    "STYLES",
    "SynthesisResult",
    "TTSBackend",
    "create_backend",
]
