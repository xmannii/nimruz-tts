"""Async orchestration layer connecting TextFrontend, VoiceRegistry, and TTSBackend."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, List, Optional, Tuple

import numpy as np

from nimruz_tts.api.audio import (
    encode_audio,
    master_audio,
    resample_audio,
    stitch_audio_chunks,
    trim_chunk_edges,
)
from nimruz_tts.api.backends.base import TTSBackend
from nimruz_tts.api.config import APISettings
from nimruz_tts.api.frontend import TextChunk, TextFrontend, plan_text_chunks
from nimruz_tts.api.schemas import SpeechRequest
from nimruz_tts.api.voices import VoiceRegistry

# Matches Stage 1 Arm C & Phase 2 training cap (--max-prev-patches 64 = 10.24s @ 6.25 Hz)
MAX_CONT_PREV_PATCHES = 64
# Keep multi-chunk continuation turns <= 125 Persian chars (~5-8.5s = 30-55 patches)
# so prev_patches stays reliably inside MAX_CONT_PREV_PATCHES instead of silently resetting.
CONT_MAX_CHUNK_CHARS = 125


def _count_audio_patches(patches: Optional[np.ndarray], patch_size: int = 4) -> int:
    """Count Caramel-2 audio patches from raw frames (1, T, 64) / (T, 64) or packed (1, P, 4, 64)."""
    if patches is None:
        return 0
    arr = np.asarray(patches)
    if arr.size == 0:
        return 0
    if arr.ndim == 4:
        return int(arr.shape[1])
    if arr.ndim == 3:
        return int(arr.shape[1] // patch_size)
    if arr.ndim == 2:
        return int(arr.shape[0] // patch_size)
    return 0


@dataclass
class SynthesizedAudio:
    data: bytes
    media_type: str
    sample_rate: int
    duration_s: float
    g2p_ms: float
    total_ms: float
    ttfa_ms: float
    voice: str
    normalized_text: str
    num_chunks: int = 1


@dataclass
class StreamAudioChunk:
    samples: np.ndarray  # mono float32 at target sample_rate
    sample_rate: int
    chunk_index: int
    ttfa_ms: Optional[float] = None


class TTSService:
    """Thread-safe, concurrency-controlled TTS service for HTTP and WebSocket routes."""

    def __init__(
        self,
        settings: APISettings,
        backend: TTSBackend,
        frontend: TextFrontend,
        voices: VoiceRegistry,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.frontend = frontend
        self.voices = voices
        self._semaphore = asyncio.Semaphore(max(1, int(settings.max_concurrent_jobs)))

    def _validate_length(self, text: str) -> None:
        if len(text) > self.settings.max_input_chars:
            raise ValueError(
                f"Input text exceeds max_input_chars ({len(text)} > {self.settings.max_input_chars})."
            )

    def _prepare_chunks(
        self,
        text: str,
        text_mode: Optional[str],
        phonemize_latin: Optional[bool],
    ) -> Tuple[List[Tuple[TextChunk, str]], float]:
        t0 = time.perf_counter()
        planned = plan_text_chunks(text, max_chars=self.settings.max_chunk_chars)
        if (
            self.settings.enable_continuation
            and len(planned) > 1
            and hasattr(self.backend, "synthesize_with_patches")
            and self.settings.max_chunk_chars > CONT_MAX_CHUNK_CHARS
        ):
            planned = plan_text_chunks(text, max_chars=CONT_MAX_CHUNK_CHARS)
        prepared: List[Tuple[TextChunk, str]] = []
        for chunk in planned:
            norm = self.frontend.prepare(
                chunk.text, text_mode=text_mode, phonemize_latin=phonemize_latin
            )
            if norm.strip():
                prepared.append((chunk, norm))
        if not prepared:
            raise ValueError("Input text produced empty normalized text.")
        g2p_ms = (time.perf_counter() - t0) * 1000.0
        return prepared, g2p_ms

    def _is_anomalous_take(self, wav: np.ndarray, raw_chars: int) -> bool:
        """Detect silent, severely truncated, or runaway-loop takes on long-form chunks."""
        if self.backend.backend_name == "mock" or raw_chars < 45:
            return False
        if wav.size == 0:
            return True
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
        if rms < 0.004:
            return True
        dur_s = len(wav) / float(self.backend.sample_rate)
        sec_per_char = dur_s / float(max(raw_chars, 1))
        return sec_per_char < 0.025 or sec_per_char > 0.25

    def _synthesize_chunk_guarded(
        self,
        raw_text: str,
        chunk_text: str,
        voice: str,
        tone: str,
        steps: int,
        best_of: int,
        seed: int,
        schedule: str,
        prev_text: Optional[str] = None,
        prev_patches: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        supports_cont = hasattr(self.backend, "synthesize_with_patches")
        if supports_cont:
            res, patches = self.backend.synthesize_with_patches(  # type: ignore[attr-defined]
                text=chunk_text,
                voice=voice,
                style=tone,
                steps=steps,
                best_of=best_of,
                seed=seed,
                schedule=schedule,
                master=False,
                voip_conditioning=False,
                prev_text=prev_text,
                prev_patches=prev_patches,
            )
            wav = res.audio
        else:
            res = self.backend.synthesize(
                text=chunk_text,
                voice=voice,
                style=tone,
                steps=steps,
                best_of=best_of,
                seed=seed,
                schedule=schedule,
                master=False,
                voip_conditioning=False,
            )
            wav, patches = res.audio, None

        if not self._is_anomalous_take(wav, len(raw_text)):
            return wav, patches

        # Single deterministic fallback retry (stateless so a bad continuation context never cascades)
        if supports_cont:
            retry_res, retry_patches = self.backend.synthesize_with_patches(  # type: ignore[attr-defined]
                text=chunk_text,
                voice=voice,
                style=tone,
                steps=steps,
                best_of=best_of,
                seed=seed + 1009,
                schedule=schedule,
                master=False,
                voip_conditioning=False,
            )
            retry = retry_res.audio
        else:
            retry = self.backend.synthesize(
                text=chunk_text,
                voice=voice,
                style=tone,
                steps=steps,
                best_of=best_of,
                seed=seed + 1009,
                schedule=schedule,
                master=False,
                voip_conditioning=False,
            ).audio
            retry_patches = None

        if not self._is_anomalous_take(retry, len(raw_text)):
            return retry, retry_patches

        # Both outside ideal bounds: pick the take closer to natural Persian speaking rate (~0.075 s/char)
        target_dur = len(raw_text) * 0.075
        d1 = abs(len(wav) / float(self.backend.sample_rate) - target_dur)
        d2 = abs(len(retry) / float(self.backend.sample_rate) - target_dur)
        return (retry, retry_patches) if d2 < d1 else (wav, patches)

    def _synthesize_sync(
        self,
        chunks: List[Tuple[TextChunk, str]],
        voice: str,
        tone: str,
        steps: int,
        best_of: int,
        seed: int,
        schedule: str,
        master: bool,
    ) -> np.ndarray:
        wavs: List[np.ndarray] = []
        pauses_ms: List[int] = []
        prev_text: Optional[str] = None
        prev_patches: Optional[np.ndarray] = None
        use_cont = (self.settings.enable_continuation and len(chunks) > 1
                    and hasattr(self.backend, "synthesize_with_patches"))
        for idx, (meta, chunk_text) in enumerate(chunks):
            wav, patches = self._synthesize_chunk_guarded(
                raw_text=meta.text,
                chunk_text=chunk_text,
                voice=voice,
                tone=tone,
                steps=steps,
                best_of=best_of,
                seed=seed + idx,
                schedule=schedule,
                prev_text=prev_text if use_cont else None,
                prev_patches=prev_patches if use_cont else None,
            )
            wavs.append(wav)
            pauses_ms.append(meta.pause_after_ms)
            if use_cont and patches is not None and 0 < _count_audio_patches(patches) <= MAX_CONT_PREV_PATCHES:
                prev_text = chunk_text
                prev_patches = patches
            else:
                prev_text = None
                prev_patches = None

        full_wav = stitch_audio_chunks(
            wavs,
            pauses_ms=pauses_ms,
            rate=self.backend.sample_rate,
            level_match=len(wavs) > 1,
        )
        if master:
            full_wav = master_audio(
                full_wav,
                rate=self.backend.sample_rate,
                voip_conditioning=self.settings.enable_voip_conditioning,
            )
        return full_wav

    async def synthesize_http(self, req: SpeechRequest) -> SynthesizedAudio:
        """Full-utterance synthesis for ``POST /v1/audio/speech`` (non-streaming)."""
        self._validate_length(req.input)
        voice = self.voices.resolve(req.voice)
        tone = req.tone or "normal"
        steps = req.steps or self.settings.default_steps
        best_of = req.best_of or self.settings.default_best_of
        seed = req.seed if req.seed is not None else self.settings.default_seed
        schedule = req.schedule or self.settings.default_schedule
        master = self.settings.enable_mastering if req.master is None else req.master

        t0 = time.perf_counter()
        chunks, g2p_ms = await asyncio.to_thread(
            self._prepare_chunks, req.input, req.text_mode, req.phonemize_latin
        )
        timeout_s = max(
            float(self.settings.request_timeout_s),
            float(len(chunks)) * float(self.settings.per_chunk_timeout_s),
        )

        async with self._semaphore:
            wav = await asyncio.wait_for(
                asyncio.to_thread(
                    self._synthesize_sync,
                    chunks,
                    voice,
                    tone,
                    steps,
                    best_of,
                    seed,
                    schedule,
                    master,
                ),
                timeout=timeout_s,
            )

        encoded, media_type = await asyncio.to_thread(
            encode_audio,
            wav,
            self.backend.sample_rate,
            req.response_format,
            req.sample_rate,
            req.speed,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = len(wav) / float(self.backend.sample_rate)
        return SynthesizedAudio(
            data=encoded,
            media_type=media_type,
            sample_rate=req.sample_rate,
            duration_s=duration_s,
            g2p_ms=g2p_ms,
            total_ms=total_ms,
            ttfa_ms=total_ms,
            voice=voice,
            normalized_text=" ".join(norm for _, norm in chunks),
            num_chunks=len(chunks),
        )

    async def stream_audio(
        self,
        text: str,
        voice: Optional[str] = None,
        tone: str = "normal",
        steps: Optional[int] = None,
        seed: Optional[int] = None,
        schedule: Optional[str] = None,
        chunk_patches: Optional[int] = None,
        sample_rate: int = 48000,
        text_mode: Optional[str] = None,
        phonemize_latin: Optional[bool] = None,
    ) -> Tuple[str, str, int, AsyncIterator[StreamAudioChunk]]:
        """Plan text chunks and return ``(resolved_voice, preview_norm_text, total_chunks, async_chunk_iter)``.

        Uses pipelined lazy G2P: only chunk 0 is phonemized before starting playback so TTFA
        remains constant (~320 ms) even on multi-thousand-character long texts.
        """
        self._validate_length(text)
        resolved_voice = self.voices.resolve(voice)
        eff_steps = steps or self.settings.default_stream_steps
        eff_seed = seed if seed is not None else self.settings.default_seed
        eff_schedule = schedule or self.settings.default_schedule
        eff_patches = chunk_patches or self.settings.stream_chunk_patches

        t0 = time.perf_counter()
        planned = plan_text_chunks(text, max_chars=self.settings.max_chunk_chars)
        if not planned:
            raise ValueError("Input text produced empty normalized text.")

        # Prepare only the first non-empty chunk eagerly for instant TTFA
        first_idx = -1
        first_norm = ""
        for idx, ch in enumerate(planned):
            norm = await asyncio.to_thread(
                self.frontend.prepare, ch.text, text_mode, phonemize_latin
            )
            if norm.strip():
                first_idx = idx
                first_norm = norm
                break
        if first_idx < 0:
            raise ValueError("Input text produced empty normalized text.")

        planned = planned[first_idx:]
        total_chunks = len(planned)
        normalized_preview = (
            first_norm
            if total_chunks == 1
            else f"{first_norm} … (+{total_chunks - 1} chunks)"
        )

        async def _generator() -> AsyncIterator[StreamAudioChunk]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[object] = asyncio.Queue(maxsize=8)
            cancel_event = threading.Event()
            sentinel = object()

            def _producer() -> None:
                try:
                    for idx, meta in enumerate(planned):
                        if cancel_event.is_set():
                            break
                        if idx == 0:
                            chunk_text = first_norm
                        else:
                            chunk_text = self.frontend.prepare(
                                meta.text, text_mode=text_mode, phonemize_latin=phonemize_latin
                            )
                            if not chunk_text.strip():
                                continue

                        emitted_any = False
                        for raw_audio in self.backend.stream(
                            text=chunk_text,
                            voice=resolved_voice,
                            style=tone,
                            steps=eff_steps,
                            seed=eff_seed + idx,
                            schedule=eff_schedule,
                            chunk_patches=eff_patches,
                        ):
                            if cancel_event.is_set():
                                return
                            if not emitted_any:
                                raw_audio = trim_chunk_edges(
                                    raw_audio,
                                    rate=self.backend.sample_rate,
                                    trim_tail=False,
                                )
                            emitted_any = True
                            out = resample_audio(raw_audio, self.backend.sample_rate, sample_rate)
                            fut = asyncio.run_coroutine_threadsafe(queue.put(out), loop)
                            fut.result()

                        # Insert natural inter-chunk pause in streaming mode so long-text sentences breathe
                        if emitted_any and idx + 1 < len(planned) and meta.pause_after_ms > 0 and not cancel_event.is_set():
                            pause_samples = int(round(sample_rate * meta.pause_after_ms / 1000.0))
                            if pause_samples > 0:
                                gap = np.zeros(pause_samples, dtype=np.float32)
                                fut = asyncio.run_coroutine_threadsafe(queue.put(gap), loop)
                                fut.result()
                except Exception as exc:
                    fut = asyncio.run_coroutine_threadsafe(queue.put(exc), loop)
                    fut.result()
                finally:
                    fut = asyncio.run_coroutine_threadsafe(queue.put(sentinel), loop)
                    fut.result()

            async with self._semaphore:
                worker = threading.Thread(target=_producer, daemon=True)
                worker.start()
                chunk_idx = 0
                try:
                    while True:
                        item = await queue.get()
                        if item is sentinel:
                            break
                        if isinstance(item, Exception):
                            raise item
                        samples: np.ndarray = item  # type: ignore[assignment]
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0 if chunk_idx == 0 else None
                        yield StreamAudioChunk(
                            samples=samples,
                            sample_rate=sample_rate,
                            chunk_index=chunk_idx,
                            ttfa_ms=ttfa_ms,
                        )
                        chunk_idx += 1
                finally:
                    cancel_event.set()
                    worker.join(timeout=2.0)

        return resolved_voice, normalized_preview, total_chunks, _generator()

    async def reload_voices(
        self,
        voices_path: Optional[Path] = None,
        manifest_path: Optional[Path] = None,
    ) -> List[str]:
        target_voices = voices_path or self.settings.resolved_voices_path
        target_manifest = manifest_path or self.settings.resolved_voices_manifest
        voice_ids = await asyncio.to_thread(self.backend.reload_voices, target_voices)
        self.voices = VoiceRegistry.from_paths(
            voices_path=target_voices if target_voices.exists() else None,
            manifest_path=target_manifest,
            voice_ids=voice_ids,
            default_voice=self.settings.default_voice,
            sample_rate=self.backend.sample_rate,
        )
        return self.voices.voice_ids()

    async def warmup(self) -> None:
        voice = self.voices.default_voice_id
        if voice is None:
            return
        await asyncio.to_thread(
            self.backend.synthesize,
            self.frontend.prepare("سلام"),
            voice,
            "normal",
            4,
            1,
            self.settings.default_seed,
            self.settings.default_schedule,
            False,
            False,
        )
