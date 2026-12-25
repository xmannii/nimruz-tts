"""Environment-backed configuration for the Pashmak TTS API server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

BackendKind = Literal["auto", "mlx", "torch", "mock"]
TextMode = Literal["phoneme", "persian", "tagged", "hybrid"]
TorchDtype = Literal["bf16", "fp16", "fp32"]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_path(name: str, default: Optional[Path] = None) -> Optional[Path]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return Path(raw).expanduser()


def _default_g2p_dir() -> Path:
    v3 = REPO_ROOT / "weights" / "nimruz-g2p-v3"
    if v3.exists():
        return v3
    return REPO_ROOT / "weights" / "negara-g2p-v7.1"


def _default_ezafe_head_path() -> Optional[Path]:
    v4 = REPO_ROOT / "weights" / "nimruz-g2p-v4-ezafe" / "ezafe_head.pt"
    return v4 if v4.exists() else None


def _default_parsbert_dir() -> Optional[Path]:
    v5 = REPO_ROOT / "weights" / "nimruz-g2p-v5"
    return v5 if (v5 / "model.safetensors").exists() else None


def _parse_extra_models(raw: Optional[str]) -> Tuple[Tuple[str, Path], ...]:
    if not raw:
        return ()
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        mid, p = item.split("=", 1)
        mid = mid.strip()
        p_obj = Path(p.strip()).expanduser().resolve()
        if mid and p_obj.exists():
            out.append((mid, p_obj))
    return tuple(out)


def _parse_csv(raw: Optional[str]) -> Tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class APISettings:
    """Runtime settings for the Pashmak TTS server.

    All fields can be configured via ``PASHMAK_*`` environment variables or
    passed explicitly to ``create_app(settings=...)``.
    """

    model_id: str = "pashmak-2"
    backend: BackendKind = "auto"
    weights_dir: Path = field(default_factory=lambda: REPO_ROOT / "weights" / "caramel-2")
    extra_models: Tuple[Tuple[str, Path], ...] = ()
    voices_path: Optional[Path] = None
    voices_manifest: Optional[Path] = None
    g2p_dir: Optional[Path] = field(default_factory=_default_g2p_dir)
    ezafe_head_path: Optional[Path] = field(default_factory=_default_ezafe_head_path)
    parsbert_dir: Optional[Path] = field(default_factory=_default_parsbert_dir)
    g2p_device: str = "cpu"
    text_mode: TextMode = "phoneme"
    phonemize_latin: bool = True

    # PyTorch backend options (scales from 8 GB RTX up to RTX 4090 / A100 / H100)
    torch_device: str = "auto"
    torch_dtype: TorchDtype = "bf16"
    torch_compile: Optional[str] = None  # None | "default" | "reduce-overhead" | "max-autotune"

    # Generation defaults
    default_voice: Optional[str] = None
    default_steps: int = 16
    default_stream_steps: int = 8
    default_best_of: int = 2
    # Buffered synthesis on backends supporting previous audio. Streaming is independent.
    enable_continuation: bool = True
    default_seed: int = 697
    default_schedule: str = "cosine125_180"
    enable_mastering: bool = True
    enable_voip_conditioning: bool = False
    stream_chunk_patches: int = 2  # 2 patches = 8 latent frames = 320 ms @ 48 kHz

    # Serving limits & security
    max_input_chars: int = 50000
    max_chunk_chars: int = 240
    max_concurrent_jobs: int = 1
    request_timeout_s: float = 120.0
    per_chunk_timeout_s: float = 90.0
    api_keys: Tuple[str, ...] = ()
    cors_origins: Tuple[str, ...] = ("*",)
    warmup_on_startup: bool = False

    # Network defaults (used by CLI)
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "APISettings":
        weights_dir = _env_path("PASHMAK_WEIGHTS_DIR", REPO_ROOT / "weights" / "caramel-2")
        assert weights_dir is not None
        g2p_raw = os.getenv("PASHMAK_G2P_DIR")
        if g2p_raw is not None and g2p_raw.strip().lower() in {"none", "off", "disabled"}:
            g2p_dir: Optional[Path] = None
        else:
            g2p_dir = _env_path("PASHMAK_G2P_DIR", _default_g2p_dir())

        ezafe_raw = os.getenv("PASHMAK_EZAFE_HEAD")
        if ezafe_raw is not None and ezafe_raw.strip().lower() in {"none", "off", "disabled"}:
            ezafe_head_path: Optional[Path] = None
        else:
            ezafe_head_path = _env_path("PASHMAK_EZAFE_HEAD", _default_ezafe_head_path())

        parsbert_raw = os.getenv("PASHMAK_G2P_V5")
        if parsbert_raw is not None and parsbert_raw.strip().lower() in {"none", "off", "disabled"}:
            parsbert_dir: Optional[Path] = None
        else:
            parsbert_dir = _env_path("PASHMAK_G2P_V5", _default_parsbert_dir())

        backend_raw = os.getenv("PASHMAK_BACKEND", "auto").strip().lower()
        if backend_raw not in {"auto", "mlx", "torch", "mock"}:
            raise ValueError(f"Invalid PASHMAK_BACKEND={backend_raw!r}; expected auto|mlx|torch|mock")

        text_mode_raw = os.getenv("PASHMAK_TEXT_MODE", "phoneme").strip().lower()
        if text_mode_raw not in {"phoneme", "persian", "tagged", "hybrid"}:
            raise ValueError(f"Invalid PASHMAK_TEXT_MODE={text_mode_raw!r}; expected phoneme|persian|tagged|hybrid")

        dtype_raw = os.getenv("PASHMAK_TORCH_DTYPE", "bf16").strip().lower()
        if dtype_raw not in {"bf16", "fp16", "fp32"}:
            raise ValueError(f"Invalid PASHMAK_TORCH_DTYPE={dtype_raw!r}; expected bf16|fp16|fp32")

        return cls(
            model_id=os.getenv("PASHMAK_MODEL_ID", "pashmak-2").strip() or "pashmak-2",
            backend=backend_raw,  # type: ignore[arg-type]
            weights_dir=weights_dir,
            extra_models=_parse_extra_models(os.getenv("PASHMAK_EXTRA_MODELS")),
            voices_path=_env_path("PASHMAK_VOICES_PATH"),
            voices_manifest=_env_path("PASHMAK_VOICES_MANIFEST"),
            g2p_dir=g2p_dir,
            ezafe_head_path=ezafe_head_path,
            parsbert_dir=parsbert_dir,
            g2p_device=os.getenv("PASHMAK_G2P_DEVICE", "cpu").strip() or "cpu",
            text_mode=text_mode_raw,  # type: ignore[arg-type]
            phonemize_latin=_env_bool("PASHMAK_PHONEMIZE_LATIN", True),
            torch_device=os.getenv("PASHMAK_TORCH_DEVICE", "auto").strip() or "auto",
            torch_dtype=dtype_raw,  # type: ignore[arg-type]
            torch_compile=(os.getenv("PASHMAK_TORCH_COMPILE", "").strip() or None),
            default_voice=os.getenv("PASHMAK_DEFAULT_VOICE") or None,
            default_steps=_env_int("PASHMAK_DEFAULT_STEPS", 16),
            default_stream_steps=_env_int("PASHMAK_DEFAULT_STREAM_STEPS", 8),
            default_best_of=_env_int("PASHMAK_DEFAULT_BEST_OF", 2),
            enable_continuation=_env_bool("PASHMAK_ENABLE_CONTINUATION", True),
            default_seed=_env_int("PASHMAK_DEFAULT_SEED", 697),
            default_schedule=os.getenv("PASHMAK_DEFAULT_SCHEDULE", "cosine125_180").strip(),
            enable_mastering=_env_bool("PASHMAK_ENABLE_MASTERING", True),
            enable_voip_conditioning=_env_bool("PASHMAK_ENABLE_VOIP_CONDITIONING", False),
            stream_chunk_patches=_env_int("PASHMAK_STREAM_CHUNK_PATCHES", 2),
            max_input_chars=_env_int("PASHMAK_MAX_INPUT_CHARS", 50000),
            max_chunk_chars=_env_int("PASHMAK_MAX_CHUNK_CHARS", 240),
            max_concurrent_jobs=_env_int("PASHMAK_MAX_CONCURRENT_JOBS", 1),
            request_timeout_s=_env_float("PASHMAK_REQUEST_TIMEOUT_S", 120.0),
            per_chunk_timeout_s=_env_float("PASHMAK_PER_CHUNK_TIMEOUT_S", 90.0),
            api_keys=_parse_csv(os.getenv("PASHMAK_API_KEYS")),
            cors_origins=_parse_csv(os.getenv("PASHMAK_CORS_ORIGINS")) or ("*",),
            warmup_on_startup=_env_bool("PASHMAK_WARMUP_ON_STARTUP", False),
            host=os.getenv("PASHMAK_HOST", "0.0.0.0").strip() or "0.0.0.0",
            port=_env_int("PASHMAK_PORT", 8000),
        )

    @property
    def resolved_voices_path(self) -> Path:
        if self.voices_path is not None:
            return self.voices_path.resolve()
        return (self.weights_dir / "voices.safetensors").resolve()

    @property
    def resolved_voices_manifest(self) -> Optional[Path]:
        if self.voices_manifest is not None:
            return self.voices_manifest.resolve()
        candidate = (self.resolved_voices_path.parent / "voices.json").resolve()
        return candidate if candidate.exists() else None
