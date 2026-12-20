"""Shared TTS backend interface, tokenizer, guidance schedule, and acoustic reranking."""

from __future__ import annotations

import abc
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
from scipy import signal
from tokenizers import Tokenizer

from nimruz_tts.pashmak3 import PASHMAK3_SPECIAL_TOKENS

SAMPLE_RATE = 48000
BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS: Dict[str, int] = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
SPECIAL_TOKENS: Dict[str, int] = {**PAUSE_TOKENS, **PASHMAK3_SPECIAL_TOKENS}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")
SPECIAL_RE = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")

STYLES: Dict[str, str] = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}

SCHEDULES: Dict[str, Tuple[str, float, float]] = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}


class CaramelTokenizer:
    """BPE tokenizer wrapper preserving Caramel-2 pause tokens."""

    def __init__(self, path: Path) -> None:
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in SPECIAL_RE.split(text):
            if chunk in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(self._tok.encode(chunk.strip(), add_special_tokens=False).ids)
        return ids


def guidance_schedule(n_steps: int, name: str = "cosine125_180") -> Tuple[np.ndarray, np.ndarray, int]:
    """Return ``(t_span, guidance_weights, zero_steps)`` matching Caramel-2 CFG-Zero*."""
    if name not in SCHEDULES:
        raise ValueError(f"Unknown schedule {name!r}. Choose from: {', '.join(SCHEDULES)}")
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def score_candidates(
    candidates: List[Tuple[np.ndarray, np.ndarray, bool]],
    ref_feat: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> int:
    """Rank batched candidates by HNR clarity, pause cleanliness, speaker match, and pace consensus."""
    if len(candidates) <= 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        n_f = (len(band) - win) // hop + 1
        strides = (band.strides[0] * hop, band.strides[0])
        frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=strides)
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.as_strided(
            mid, shape=(n_f, win), strides=(mid.strides[0] * hop, mid.strides[0])
        )
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = 2.6 * hnr - 2.2 * fry_frac - 3.5 * bleed_pen + 1.6 * sim - 2.2 * dur_dev - stop_pen
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    duration_s: float
    elapsed_s: float
    ttfa_s: float


class TTSBackend(abc.ABC):
    """Abstract interface implemented by MLX, PyTorch (8 GB RTX), and Mock backends."""

    backend_name: str = "base"
    device: str = "cpu"
    sample_rate: int = SAMPLE_RATE

    @abc.abstractmethod
    def list_voice_ids(self) -> List[str]:
        """Return all voice IDs loaded into this backend."""

    @abc.abstractmethod
    def reload_voices(self, voices_path: Path) -> List[str]:
        """Reload baked voice KV caches from ``voices_path``."""

    @abc.abstractmethod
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
        """Synthesize a full utterance into a mono float32 waveform."""

    @abc.abstractmethod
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
        """Yield contiguous mono float32 chunks (~320 ms for chunk_patches=2)."""
