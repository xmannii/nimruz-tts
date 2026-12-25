"""Pydantic schemas for OpenAI-compatible HTTP TTS and WebSocket streaming."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AudioFormat = Literal["wav", "pcm", "mp3", "opus", "flac", "aac"]
StreamFormat = Literal["pcm_s16le", "pcm_f32le"]
ToneName = Literal["normal", "thinking", "happy", "excited", "serious", "shout"]
ScheduleName = Literal["cosine125_180", "cosine130_185", "linear120_185", "flat125"]
TextModeName = Literal["phoneme", "persian", "tagged", "hybrid"]

SUPPORTED_TONES: tuple[str, ...] = ("normal", "thinking", "happy", "excited", "serious", "shout")
SUPPORTED_SCHEDULES: tuple[str, ...] = ("cosine125_180", "cosine130_185", "linear120_185", "flat125")
SUPPORTED_SAMPLE_RATES: tuple[int, ...] = (8000, 16000, 22050, 24000, 44100, 48000)


class SpeechRequest(BaseModel):
    """OpenAI-compatible ``POST /v1/audio/speech`` payload with Pashmak extensions."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(default="pashmak-2", description="Model identifier (e.g. pashmak-2, pashmak-2.5, tts-1).")
    input: str = Field(..., min_length=1, description="Text to synthesize (Persian, English, or FA-EN mixed).")
    voice: Optional[str] = Field(default=None, description="Registered voice ID (uses server default if omitted).")
    response_format: AudioFormat = Field(default="wav", description="Output container/codec format.")
    speed: float = Field(default=1.0, ge=0.25, le=4.0, description="Playback speed multiplier (1.0 = native).")

    # Pashmak-specific optional extensions (supported via OpenAI SDK `extra_body`)
    tone: Optional[ToneName] = Field(default=None, description="Delivery tone (normal, thinking, happy, excited, serious, shout).")
    style: Optional[ToneName] = Field(default=None, description="Alias for `tone`.")
    steps: Optional[int] = Field(default=None, ge=2, le=32, description="Flow-matching ODE steps.")
    best_of: Optional[int] = Field(default=None, ge=1, le=4, description="Parallel reranking candidates (non-streaming).")
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1, description="Deterministic RNG seed.")
    schedule: Optional[ScheduleName] = Field(default=None, description="CFG-Zero* guidance schedule.")
    stream: bool = Field(default=False, description="Stream audio chunks over HTTP chunked transfer.")
    sample_rate: int = Field(default=48000, description="Output sample rate in Hz (native 48000).")
    text_mode: Optional[TextModeName] = Field(default=None, description="Frontend mode override: phoneme or persian.")
    phonemize_latin: Optional[bool] = Field(default=None, description="Map inline English spans to collision-free phonemes.")
    master: Optional[bool] = Field(default=None, description="Apply -16 LUFS mastering (non-streaming only).")

    @field_validator("input")
    @classmethod
    def _strip_and_validate_input(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("input must contain non-whitespace characters")
        return cleaned

    @field_validator("sample_rate")
    @classmethod
    def _validate_sample_rate(cls, v: int) -> int:
        if v not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SUPPORTED_SAMPLE_RATES}")
        return v

    @model_validator(mode="after")
    def _resolve_tone_alias(self) -> "SpeechRequest":
        if self.tone is None and self.style is not None:
            self.tone = self.style
        if self.tone is None:
            self.tone = "normal"
        return self


class WSStreamRequest(BaseModel):
    """Client JSON message sent over ``WS /v1/audio/stream`` to start an utterance."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["speak", "synthesize", "ping"] = Field(default="speak")
    model: Optional[str] = Field(default=None, description="Optional model identifier override.")
    text: Optional[str] = Field(default=None, description="Text to speak.")
    input: Optional[str] = Field(default=None, description="Alias for `text`.")
    voice: Optional[str] = Field(default=None)
    tone: Optional[ToneName] = Field(default=None)
    style: Optional[ToneName] = Field(default=None)
    format: StreamFormat = Field(default="pcm_s16le")
    sample_rate: int = Field(default=48000)
    steps: Optional[int] = Field(default=None, ge=2, le=32)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)
    schedule: Optional[ScheduleName] = Field(default=None)
    chunk_patches: Optional[int] = Field(default=None, ge=1, le=8)
    text_mode: Optional[TextModeName] = Field(default=None)
    phonemize_latin: Optional[bool] = Field(default=None)
    request_id: Optional[str] = Field(default=None)

    @field_validator("sample_rate")
    @classmethod
    def _validate_sr(cls, v: int) -> int:
        if v not in SUPPORTED_SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SUPPORTED_SAMPLE_RATES}")
        return v

    @model_validator(mode="after")
    def _normalize_fields(self) -> "WSStreamRequest":
        if self.type == "ping":
            return self
        text = (self.text if self.text is not None else self.input) or ""
        text = text.strip()
        if not text:
            raise ValueError("text is required and must be non-empty")
        self.text = text
        if self.tone is None:
            self.tone = self.style or "normal"
        return self


class VoiceInfo(BaseModel):
    id: str
    name: str
    language: str = "fa-IR"
    gender: Optional[str] = None
    description: Optional[str] = None
    default_tone: ToneName = "normal"
    tags: List[str] = Field(default_factory=list)
    sample_rate: int = 48000
    ref_patches: Optional[int] = None


class VoiceListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: List[VoiceInfo]


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 1766188800
    owned_by: str = "nimruz"
    sample_rate: int = 48000
    tones: List[str] = Field(default_factory=lambda: list(SUPPORTED_TONES))
    formats: List[str] = Field(default_factory=lambda: ["wav", "pcm", "mp3", "opus", "flac", "aac"])


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelInfo]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "loading"]
    ready: bool
    model: str
    backend: str
    device: str
    sample_rate: int = 48000
    voices: int = 0
    g2p_loaded: bool = False
    text_mode: str = "phoneme"


class ErrorDetail(BaseModel):
    message: str
    type: str = "invalid_request_error"
    code: Optional[str] = None
    param: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
