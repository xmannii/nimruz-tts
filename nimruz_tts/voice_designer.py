"""Studio Voice Designer for Pashmak (Caramel-2 48 kHz Persian TTS).

Turns commercially clean (CC0-1.0 / consented human / Apache-2.0) raw reference
clips into broadcast-mastered, persona-sculpted KV-cache voices for
``voices.safetensors`` + ``voices.json``:

1. Zero-phase 80 Hz high-pass rumble cut & gentle studio noise floor expander.
2. Persona-tailored parametric studio EQ (proximity warmth, boxiness cut,
   vocal presence, sibilance smoothing).
3. Smooth optical-style RMS vocal compression for close-mic studio intimacy.
4. Optional phase-vocoder tempo calibration and pitch/formant sculpting to
   create brand-new original vocal personas without impersonating any individual.
5. Broadcast loudness normalization (-18 LUFS via pyloudnorm) + soft true-peak
   limiting + clean breath-preserving trim before AudioVAE V2 KV-cache baking.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from math import gcd
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from scipy import signal

from nimruz_tts.bake_voices import bake_single_voice
from nimruz_tts.model_torch import CaramelTorchModel
from nimruz_tts.vae_encoder import AudioVAEV2Encoder


@dataclass(frozen=True)
class VoiceDesignSpec:
    """Recipe for designing and mastering one studio Pashmak voice."""

    voice_id: str
    display_name: str
    persian_name: str
    gender: str  # "female" | "male"
    role: str
    description: str
    source_wav: str
    license: str = "CC0-1.0"
    tags: Tuple[str, ...] = ()
    # Studio EQ profile (dB)
    warmth_db: float = 1.8      # 180 Hz proximity chest warmth
    mud_cut_db: float = -1.8    # 360 Hz room boxiness cut
    presence_db: float = 2.0    # 3.4 kHz vocal clarity / intimacy
    air_db: float = 1.0         # 6.0 kHz top-end sheen (negative = de-ess)
    # Dynamics & loudness
    comp_threshold_db: float = -22.0
    comp_ratio: float = 2.6
    target_lufs: float = -18.0
    # Optional acoustic sculpting (0.0 / 1.0 = untouched natural voice)
    pitch_semitones: float = 0.0   # pitch shift (via phase-vocoder + resample)
    formant_ratio: float = 1.0     # <1.0 deeper/larger vocal tract, >1.0 brighter/younger
    tempo_ratio: float = 1.0       # <1.0 calmer/slower delivery, >1.0 brisker
    max_seconds: float = 10.5
    default_tone: str = "normal"


def _resample_to(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return wav.astype(np.float32, copy=False)
    g = gcd(src_sr, dst_sr)
    return signal.resample_poly(wav, dst_sr // g, src_sr // g).astype(np.float32)


def _biquad_peaking(sr: int, f0: float, q: float, gain_db: float) -> Tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook peaking biquad filter coefficients."""
    if abs(gain_db) < 1e-3 or f0 >= sr * 0.48:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_lin
    return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])


def _biquad_highshelf(sr: int, f0: float, gain_db: float, slope: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    if abs(gain_db) < 1e-3 or f0 >= sr * 0.48:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((a_lin + 1.0 / a_lin) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * np.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w0)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w0)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w0 - two_sqrt_a_alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])


def _apply_zero_phase_filter(wav: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    if len(wav) < 32 or (np.allclose(b, [1, 0, 0]) and np.allclose(a, [1, 0, 0])):
        return wav
    return signal.filtfilt(b, a, wav).astype(np.float32)


def _phase_vocoder_time_stretch(wav: np.ndarray, rate: float, sr: int = 16000) -> np.ndarray:
    """Clean STFT phase-vocoder time stretch (rate > 1 = faster, rate < 1 = slower)."""
    if abs(rate - 1.0) < 1e-3 or len(wav) < 1024:
        return wav.astype(np.float32)
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    _, _, stft = signal.stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    n_bins, n_frames = stft.shape
    time_steps = np.arange(0, n_frames - 1, rate, dtype=np.float64)
    if len(time_steps) < 2:
        return wav.astype(np.float32)

    omega = 2.0 * np.pi * hop * np.arange(n_bins) / n_fft
    phase_acc = np.angle(stft[:, 0]).astype(np.float64)
    out_stft = np.zeros((n_bins, len(time_steps)), dtype=np.complex128)

    for idx, t in enumerate(time_steps):
        i0 = int(np.floor(t))
        i1 = min(i0 + 1, n_frames - 1)
        frac = t - i0
        mag = (1.0 - frac) * np.abs(stft[:, i0]) + frac * np.abs(stft[:, i1])
        dphi = np.angle(stft[:, i1]) - np.angle(stft[:, i0]) - omega
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        phase_acc += omega + dphi
        out_stft[:, idx] = mag * np.exp(1j * phase_acc)

    _, stretched = signal.istft(out_stft, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return stretched.astype(np.float32)


def _warp_spectral_envelope(wav: np.ndarray, formant_ratio: float, sr: int = 16000) -> np.ndarray:
    """Shift vocal-tract formants independently of F0 via cepstral envelope warping.

    formant_ratio < 1.0 -> longer vocal tract (warmer, deeper, more mature).
    formant_ratio > 1.0 -> shorter vocal tract (brighter, lighter, younger).
    """
    if abs(formant_ratio - 1.0) < 1e-3 or len(wav) < 1024:
        return wav.astype(np.float32)
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    _, _, stft = signal.stft(wav, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    mag = np.abs(stft)
    phase = np.angle(stft)
    n_bins = mag.shape[0]

    # Smooth log-magnitude spectral envelope via low-quefrency real cepstrum
    log_mag = np.log(mag + 1e-6)
    ceps = np.fft.irfft(log_mag, axis=0)
    lifter_bins = max(16, int(sr / 650.0))  # ~24 bins at 16kHz separates formants from F0 harmonics
    lifter = np.zeros(ceps.shape[0], dtype=np.float32)
    lifter[0] = 1.0
    lifter[1:lifter_bins] = 1.0
    lifter[-lifter_bins + 1 :] = 1.0
    # Cosine taper at lifter edge to avoid ringing
    taper = np.linspace(1.0, 0.0, 6, dtype=np.float32)
    lifter[lifter_bins - 6 : lifter_bins] = taper
    lifter[-lifter_bins + 1 : -lifter_bins + 7] = taper[::-1]
    env = np.fft.rfft(ceps * lifter[:, None], axis=0).real  # (n_bins, frames)

    # Warp envelope along frequency axis
    bin_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(bin_idx / formant_ratio, 0.0, n_bins - 1.0)
    warped_env = np.empty_like(env)
    for t in range(env.shape[1]):
        warped_env[:, t] = np.interp(src_idx, bin_idx, env[:, t])

    # Preserve fine harmonic excitation (F0), swap spectral envelope
    delta = np.clip(warped_env - env, -1.6, 1.6)
    new_mag = mag * np.exp(delta)
    _, out = signal.istft(new_mag * np.exp(1j * phase), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return out[: len(wav)].astype(np.float32)


def _sculpt_pitch_formant_tempo(
    wav: np.ndarray,
    sr: int,
    pitch_semitones: float = 0.0,
    formant_ratio: float = 1.0,
    tempo_ratio: float = 1.0,
) -> np.ndarray:
    """Apply subtle, natural pitch, formant, and tempo sculpting without chipmunk artifacts."""
    out = wav.astype(np.float32)
    if abs(pitch_semitones) > 1e-3:
        pitch_factor = float(2.0 ** (pitch_semitones / 12.0))
        # Resample changes both pitch & formants by pitch_factor; phase-vocoder restores duration,
        # then inverse formant warp keeps natural vocal tract size unless formant_ratio overrides it.
        stretched = _phase_vocoder_time_stretch(out, rate=1.0 / pitch_factor, sr=sr)
        target_len = max(64, int(round(len(stretched) / pitch_factor)))
        out = signal.resample(stretched, target_len).astype(np.float32)
        # Cancel unwanted formant shift from resampling, then apply requested formant_ratio
        effective_formant = formant_ratio / pitch_factor
    else:
        effective_formant = formant_ratio

    if abs(effective_formant - 1.0) > 1e-3:
        out = _warp_spectral_envelope(out, effective_formant, sr=sr)

    if abs(tempo_ratio - 1.0) > 1e-3:
        out = _phase_vocoder_time_stretch(out, rate=tempo_ratio, sr=sr)

    return out.astype(np.float32)


def _trim_with_breath_margin(wav: np.ndarray, sr: int, threshold_db: float = -40.0) -> np.ndarray:
    if len(wav) < int(0.5 * sr):
        return wav
    win = int(0.02 * sr)
    hop = int(0.01 * sr)
    peak = float(np.max(np.abs(wav))) + 1e-9
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = []
    for i in range(0, len(wav) - win, hop):
        if np.sqrt(np.mean(wav[i : i + win] ** 2)) >= thresh:
            active.append(i)
    if not active:
        return wav
    start = max(0, active[0] - int(0.06 * sr))
    end = min(len(wav), active[-1] + win + int(0.10 * sr))
    trimmed = wav[start:end].copy()
    # Smooth 25ms fade-in & 45ms fade-out so KV-cache edges are click-free
    fi = min(int(0.025 * sr), len(trimmed) // 8)
    fo = min(int(0.045 * sr), len(trimmed) // 8)
    if fi > 1:
        trimmed[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        trimmed[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return trimmed


def _gentle_studio_expander(wav: np.ndarray, sr: int, floor_db: float = -38.0, max_atten_db: float = 10.0) -> np.ndarray:
    """Smooth downward expander that quiets between-word room noise without gating breaths."""
    peak = float(np.max(np.abs(wav))) + 1e-9
    env_win = max(1, int(0.025 * sr))
    kernel = np.ones(env_win, dtype=np.float32) / env_win
    rms = np.sqrt(np.convolve(wav**2, kernel, mode="same") + 1e-12)
    rms_db = 20.0 * np.log10(rms / peak + 1e-9)
    # Below floor_db, gently attenuate up to max_atten_db
    below = np.clip(floor_db - rms_db, 0.0, max_atten_db)
    gain = 10.0 ** (-0.5 * below / 20.0)
    # Smooth gain curve (~60ms) to avoid pumping
    smooth_win = max(1, int(0.06 * sr))
    gain = np.convolve(gain, np.ones(smooth_win, dtype=np.float32) / smooth_win, mode="same")
    return (wav * gain).astype(np.float32)


def _optical_vocal_compressor(
    wav: np.ndarray,
    sr: int,
    threshold_db: float = -22.0,
    ratio: float = 2.6,
) -> np.ndarray:
    """Smooth optical-style RMS compressor for forward, intimate studio vocal density."""
    win = max(1, int(0.02 * sr))
    rms = np.sqrt(np.convolve(wav**2, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    lvl_db = 20.0 * np.log10(rms + 1e-9)
    over_db = np.maximum(0.0, lvl_db - threshold_db)
    # Soft knee compression curve
    knee = 6.0
    in_knee = (lvl_db > threshold_db - knee / 2.0) & (lvl_db < threshold_db + knee / 2.0)
    gr_db = over_db * (1.0 - 1.0 / ratio)
    gr_db = np.where(
        in_knee,
        (1.0 - 1.0 / ratio) * ((lvl_db - threshold_db + knee / 2.0) ** 2) / (2.0 * knee),
        gr_db,
    )
    # Smooth release (~90ms)
    rel_win = max(1, int(0.09 * sr))
    gr_db = np.convolve(gr_db, np.ones(rel_win, dtype=np.float32) / rel_win, mode="same")
    gain = 10.0 ** (-gr_db / 20.0)
    return (wav * gain).astype(np.float32)


def _normalize_lufs_and_limit(wav: np.ndarray, sr: int, target_lufs: float = -18.0, ceiling: float = 0.85) -> np.ndarray:
    wav = wav.astype(np.float32)
    try:
        meter = pyln.Meter(sr)
        loudness = float(meter.integrated_loudness(wav.astype(np.float64)))
        if np.isfinite(loudness) and loudness > -60.0:
            gain_db = np.clip(target_lufs - loudness, -18.0, 20.0)
            wav = wav * float(10.0 ** (gain_db / 20.0))
    except Exception:
        rms = float(np.sqrt(np.mean(wav**2))) + 1e-9
        wav = wav * (0.125 / rms)
    # Transparent soft-knee true-peak ceiling limiter
    wav = (ceiling * np.tanh(wav / ceiling)).astype(np.float32)
    return wav


def master_studio_reference(spec: VoiceDesignSpec, target_sr: int = 16000) -> np.ndarray:
    """Load, sculpt, and broadcast-master a raw reference clip into a studio baking WAV."""
    wav, src_sr = sf.read(str(spec.source_wav), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = _resample_to(wav, src_sr, target_sr)
    wav = wav - float(np.mean(wav))

    # 1. Clean trim + high-pass rumble cut (75 Hz 4th-order Butterworth)
    wav = _trim_with_breath_margin(wav, target_sr)
    sos_hp = signal.butter(4, 75.0 / (target_sr / 2.0), btype="highpass", output="sos")
    wav = signal.sosfiltfilt(sos_hp, wav).astype(np.float32)

    # 2. Gentle studio noise floor cleanup
    wav = _gentle_studio_expander(wav, target_sr)

    # 3. Optional independent pitch, formant, and pacing sculpting
    wav = _sculpt_pitch_formant_tempo(
        wav,
        sr=target_sr,
        pitch_semitones=spec.pitch_semitones,
        formant_ratio=spec.formant_ratio,
        tempo_ratio=spec.tempo_ratio,
    )

    # 4. Persona-tailored broadcast studio EQ
    for f0, q, gain_db in (
        (190.0, 0.9, spec.warmth_db),
        (370.0, 1.3, spec.mud_cut_db),
        (3300.0, 1.0, spec.presence_db),
    ):
        b, a = _biquad_peaking(target_sr, f0, q, gain_db)
        wav = _apply_zero_phase_filter(wav, b, a)
    b_sh, a_sh = _biquad_highshelf(target_sr, 5800.0, spec.air_db)
    wav = _apply_zero_phase_filter(wav, b_sh, a_sh)

    # 5. Smooth optical vocal compression
    wav = _optical_vocal_compressor(
        wav,
        target_sr,
        threshold_db=spec.comp_threshold_db,
        ratio=spec.comp_ratio,
    )

    # 6. Trim to max_seconds cleanly + broadcast -18 LUFS normalization & soft ceiling
    max_samples = int(spec.max_seconds * target_sr)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    wav = _trim_with_breath_margin(wav, target_sr)
    wav = _normalize_lufs_and_limit(wav, target_sr, target_lufs=spec.target_lufs)
    return wav.astype(np.float32)


def default_flagship_persian_cast(
    cc0_dir: Path = Path("outputs/ref_clips/hub_cc0/ref_clips"),
) -> List[VoiceDesignSpec]:
    """19 diverse, 100% CC0-1.0 studio-mastered Persian voice designs (10 female + 9 male).

    All voices use pure real human recordings with phase-pure zero-phase broadcast EQ,
    smooth optical compression, and -18 LUFS normalization (no phase-vocoder warping),
    preserving maximum AudioVAE V2 acoustic fidelity.
    """
    r = lambda name: str(cc0_dir / name)
    return [
        # --- FEMALE CAST (10 distinct real human personas) ---
        VoiceDesignSpec(
            voice_id="darya",
            display_name="Darya",
            persian_name="دریا",
            gender="female",
            role="Warm Modern Assistant",
            description="Poised, warm, natural young-adult Iranian female; effortless conversational clarity.",
            source_wav=r("neyshekar_62.wav"),
            tags=("assistant", "conversational", "warm", "flagship"),
            warmth_db=2.0, mud_cut_db=-2.0, presence_db=2.2, air_db=1.2,
        ),
        VoiceDesignSpec(
            voice_id="setareh",
            display_name="Setareh",
            persian_name="ستاره",
            gender="female",
            role="Velvety Intimate Storyteller",
            description="Silky, expressive, emotionally rich female narrator with calm studio warmth.",
            source_wav=r("neyshekar_70.wav"),
            tags=("storyteller", "warm", "expressive", "audiobook", "flagship"),
            warmth_db=2.4, mud_cut_db=-1.8, presence_db=1.8, air_db=0.8,
        ),
        VoiceDesignSpec(
            voice_id="niloufar",
            display_name="Niloufar",
            persian_name="نیلوفر",
            gender="female",
            role="Crisp Executive & News",
            description="Articulate, confident, bright broadcast female for news, finance, and product demos.",
            source_wav=r("neyshekar_98.wav"),
            tags=("news", "executive", "crisp", "formal", "flagship"),
            warmth_db=1.8, mud_cut_db=-2.2, presence_db=2.4, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="saba",
            display_name="Saba",
            persian_name="صبا",
            gender="female",
            role="Soft Calm Narrator",
            description="Gentle, soothing, intimate soft-spoken female for wellness, meditation, and calm narration.",
            source_wav=r("neyshekar_45.wav"),
            tags=("soft", "calm", "soothing", "intimate"),
            warmth_db=1.6, mud_cut_db=-1.6, presence_db=1.6, air_db=-0.5,
            comp_ratio=2.2,
        ),
        VoiceDesignSpec(
            voice_id="bahar",
            display_name="Bahar",
            persian_name="بهار",
            gender="female",
            role="Clear Educational Guide",
            description="Steady, ultra-clean studio female ideal for e-learning, courses, and explainers.",
            source_wav=r("neyshekar_82.wav"),
            tags=("educational", "explainer", "clean", "steady"),
            warmth_db=2.2, mud_cut_db=-1.5, presence_db=2.4, air_db=1.6,
        ),
        VoiceDesignSpec(
            voice_id="tara",
            display_name="Tara",
            persian_name="تارا",
            gender="female",
            role="Warm Lifestyle & Podcast",
            description="Friendly, approachable, lively Iranian female built for lifestyle, podcasts, and casual chat.",
            source_wav=r("neyshekar_103.wav"),
            tags=("lifestyle", "friendly", "podcast", "conversational"),
            warmth_db=1.8, mud_cut_db=-2.0, presence_db=2.2, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="yalda",
            display_name="Yalda",
            persian_name="یلدا",
            gender="female",
            role="Bright Youthful Companion",
            description="Clear, light, upbeat young-adult female with sparkling articulation for apps and reels.",
            source_wav=r("neyshekar_94.wav"),
            tags=("bright", "youthful", "friendly", "assistant"),
            warmth_db=1.8, mud_cut_db=-1.8, presence_db=2.0, air_db=0.8,
        ),
        VoiceDesignSpec(
            voice_id="mahsa",
            display_name="Mahsa",
            persian_name="مهسا",
            gender="female",
            role="Articulate Formal Presenter",
            description="Crisp, composed, formal Iranian female suited for corporate announcements and IVR.",
            source_wav=r("neyshekar_31.wav"),
            tags=("formal", "presenter", "corporate", "crisp"),
            warmth_db=2.0, mud_cut_db=-2.0, presence_db=2.2, air_db=0.8,
        ),
        VoiceDesignSpec(
            voice_id="neda",
            display_name="Neda",
            persian_name="ندا",
            gender="female",
            role="Poised Audiobook Reader",
            description="Warm, unhurried mid-alto female with natural pacing for long-form reading and fiction.",
            source_wav=r("neyshekar_34.wav"),
            tags=("audiobook", "storyteller", "warm", "unhurried"),
            warmth_db=2.6, mud_cut_db=-1.8, presence_db=1.8, air_db=0.6,
        ),
        # --- MALE CAST (9 distinct real human personas) ---
        VoiceDesignSpec(
            voice_id="kian",
            display_name="Kian",
            persian_name="کیان",
            gender="male",
            role="Deep Cinematic Baritone",
            description="Rich, resonant close-mic baritone male for documentaries, trailers, and prestige narration.",
            source_wav=r("neyshekar_55.wav"),
            tags=("baritone", "cinematic", "documentary", "flagship"),
            warmth_db=2.4, mud_cut_db=-2.2, presence_db=2.2, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="arash",
            display_name="Arash",
            persian_name="آرش",
            gender="male",
            role="Warm Intimate Podcast Host",
            description="Smooth, approachable, warm close-mic male for podcasts, stories, and conversational AI.",
            source_wav=r("neyshekar_76.wav"),
            tags=("podcast", "warm", "conversational", "flagship"),
            warmth_db=2.2, mud_cut_db=-2.0, presence_db=2.0, air_db=0.8,
        ),
        VoiceDesignSpec(
            voice_id="sina",
            display_name="Sina",
            persian_name="سینا",
            gender="male",
            role="Friendly Modern Tech Male",
            description="Clean, relaxed young-adult Iranian male tailored for tech demos, apps, and support agents.",
            source_wav=r("neyshekar_43.wav"),
            tags=("tech", "friendly", "assistant", "modern", "flagship"),
            warmth_db=1.8, mud_cut_db=-2.0, presence_db=2.4, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="dariush",
            display_name="Dariush",
            persian_name="داریوش",
            gender="male",
            role="Authoritative Anchor",
            description="Commanding, dramatic journalist/anchor male with strong presence and deliberate pacing.",
            source_wav=r("neyshekar_87.wav"),
            tags=("anchor", "authoritative", "dramatic", "broadcast", "flagship"),
            warmth_db=2.2, mud_cut_db=-2.0, presence_db=2.2, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="parsa",
            display_name="Parsa",
            persian_name="پارسا",
            gender="male",
            role="Crisp Broadcast Presenter",
            description="Confident, punchy, crystal-clear presenter male for announcements, news, and explainers.",
            source_wav=r("neyshekar_32.wav"),
            tags=("presenter", "news", "crisp", "confident"),
            warmth_db=1.8, mud_cut_db=-2.2, presence_db=2.5, air_db=1.2,
        ),
        VoiceDesignSpec(
            voice_id="navid",
            display_name="Navid",
            persian_name="نوید",
            gender="male",
            role="Steady Explainer Male",
            description="Balanced, trustworthy mid-baritone male for courses, tutorials, and long-form reading.",
            source_wav=r("neyshekar_7.wav"),
            tags=("explainer", "steady", "audiobook", "calm"),
            warmth_db=2.0, mud_cut_db=-1.8, presence_db=2.4, air_db=1.2,
        ),
        VoiceDesignSpec(
            voice_id="sohrab",
            display_name="Sohrab",
            persian_name="سهراب",
            gender="male",
            role="Confident Business Baritone",
            description="Deep, composed executive baritone male for finance, corporate briefings, and narration.",
            source_wav=r("neyshekar_37.wav"),
            tags=("baritone", "business", "executive", "confident"),
            warmth_db=2.2, mud_cut_db=-2.2, presence_db=2.2, air_db=1.0,
        ),
        VoiceDesignSpec(
            voice_id="kaveh",
            display_name="Kaveh",
            persian_name="کاوه",
            gender="male",
            role="Youthful Clear Creator",
            description="Crisp, energetic young-adult male built for social reels, tech creators, and modern chat.",
            source_wav=r("neyshekar_54.wav"),
            tags=("youthful", "creator", "energetic", "clear"),
            warmth_db=1.8, mud_cut_db=-2.0, presence_db=2.4, air_db=1.2,
        ),
        VoiceDesignSpec(
            voice_id="amir",
            display_name="Amir",
            persian_name="امیر",
            gender="male",
            role="Warm Conversational Storyteller",
            description="Relaxed, natural everyday Iranian male for stories, dialogue, and friendly voice agents.",
            source_wav=r("neyshekar_57.wav"),
            tags=("conversational", "storyteller", "warm", "relaxed"),
            warmth_db=2.2, mud_cut_db=-1.8, presence_db=2.0, air_db=0.8,
        ),
    ]


_PERSIAN_RECORDING_NAMES: Dict[str, str] = {
    "ali": "علی",
    "aram": "آرام",
    "aylin": "آیلین",
    "mard": "مرد",
    "maryam": "مریم",
    "meysam": "میثم",
    "saba": "صبا",
    "mani": "مانی",
}


def tag_voice_specs(specs: Sequence[VoiceDesignSpec], tag: str = "G") -> List[VoiceDesignSpec]:
    """Return copies of voice specs prefixed with ``<tag>_`` and tagged with ``tag``."""
    tag_upper = tag.strip().upper()
    prefix = f"{tag_upper.lower()}_"
    tagged: List[VoiceDesignSpec] = []
    for spec in specs:
        vid = spec.voice_id if spec.voice_id.startswith(prefix) else f"{prefix}{spec.voice_id}"
        name_prefix = f"[{tag_upper}] "
        disp = spec.display_name
        if not disp.startswith(name_prefix):
            disp = f"{name_prefix}{disp}"
            if spec.persian_name and spec.persian_name not in disp:
                disp = f"{disp} ({spec.persian_name})"
        new_tags = (tag_upper,) + tuple(t for t in spec.tags if t.upper() != tag_upper)
        tagged.append(replace(spec, voice_id=vid, display_name=disp, tags=new_tags))
    return tagged


def load_recording_voice_specs(
    recordings_dir: Path = Path("recordings"),
    tag: str = "R",
) -> List[VoiceDesignSpec]:
    """Scan a user recordings folder (``*.mp3/*.wav/*.flac/*.ogg``) into studio-mastered VoiceDesignSpecs."""
    if not recordings_dir.exists():
        return []
    tag_upper = tag.strip().upper()
    prefix = f"{tag_upper.lower()}_"
    exts = {".mp3", ".wav", ".flac", ".ogg"}
    audio_files = sorted(
        p for p in recordings_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    used_ids: Dict[str, int] = {}
    specs: List[VoiceDesignSpec] = []

    for path in audio_files:
        parts = [tok for tok in path.stem.replace("_", "-").split("-") if tok]
        gender = "female" if any(t.lower() in {"female", "f", "woman"} for t in parts) else (
            "male" if any(t.lower() in {"male", "m", "man"} for t in parts) else "unknown"
        )
        base_tokens = [
            t for t in parts
            if t.lower() not in {"female", "male", "f", "m", "woman", "man"} and not t.isdigit()
        ]
        raw_name = (base_tokens[0] if base_tokens else path.stem).lower()
        count = used_ids.get(raw_name, 0) + 1
        used_ids[raw_name] = count
        vid = f"{prefix}{raw_name}" if count == 1 else f"{prefix}{raw_name}_{count}"
        title = raw_name.capitalize() if count == 1 else f"{raw_name.capitalize()} {count}"
        fa_name = _PERSIAN_RECORDING_NAMES.get(raw_name, title)
        disp = f"[{tag_upper}] {title} ({fa_name})" if fa_name != title else f"[{tag_upper}] {title}"

        # Adaptive gentle studio mastering based on each recording's actual spectral balance
        warmth_db, mud_cut_db, presence_db, air_db = 1.0, -1.4, 1.4, 0.5
        try:
            y, sr = sf.read(str(path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            spec_pow = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
            freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
            mid = float(spec_pow[(freqs >= 500) & (freqs < 4000)].sum()) + 1e-12
            hi = float(spec_pow[(freqs >= 4000) & (freqs < 12000)].sum()) + 1e-12
            lo = float(spec_pow[(freqs >= 80) & (freqs < 350)].sum()) + 1e-12
            hi_mid_db = float(10.0 * np.log10(hi / mid))
            lo_mid_db = float(10.0 * np.log10(lo / mid))
            if lo_mid_db > 4.0:
                warmth_db, mud_cut_db = 0.2, -1.0
            if hi_mid_db < -12.0:
                presence_db, air_db = 2.4, 1.8
            elif hi_mid_db > -5.0:
                presence_db, air_db = 1.0, 0.2
        except Exception:
            pass

        specs.append(
            VoiceDesignSpec(
                voice_id=vid,
                display_name=disp,
                persian_name=fa_name,
                gender=gender,
                role="Custom Recording",
                description=f"User-supplied recording ({path.name}), studio-leveled to -18 LUFS.",
                source_wav=str(path),
                license="custom-recording",
                tags=(tag_upper, "recording", gender),
                warmth_db=warmth_db,
                mud_cut_db=mud_cut_db,
                presence_db=presence_db,
                air_db=air_db,
                comp_threshold_db=-22.0,
                comp_ratio=2.0,
                target_lufs=-18.0,
                max_seconds=11.5,
            )
        )
    return specs


def bake_designed_voice_bank(
    specs: Sequence[VoiceDesignSpec],
    weights_dir: Path,
    audiovae_path: Path,
    out_voices_path: Path,
    out_manifest_path: Path,
    mastered_refs_dir: Optional[Path] = None,
    keep_existing: Optional[Path] = None,
    aliases: Optional[Mapping[str, str]] = None,
    default_voice: Optional[str] = None,
    device: str = "cpu",
) -> List[Dict[str, object]]:
    """Master all voice specs, bake KV-caches into ``voices.safetensors``, and write ``voices.json``."""
    model = CaramelTorchModel.from_pretrained(weights_dir, device=device, dtype=torch.bfloat16)
    model.eval()
    vae_enc = AudioVAEV2Encoder.from_checkpoint(audiovae_path, device=device)

    out_sd: Dict[str, torch.Tensor] = {}
    if keep_existing is not None and keep_existing.exists():
        out_sd.update(load_file(str(keep_existing)))

    if mastered_refs_dir is not None:
        mastered_refs_dir.mkdir(parents=True, exist_ok=True)

    manifest_entries: List[Dict[str, object]] = []
    for spec in specs:
        wav_16k = master_studio_reference(spec, target_sr=16000)
        if mastered_refs_dir is not None:
            sf.write(str(mastered_refs_dir / f"{spec.voice_id}.wav"), wav_16k, 16000, subtype="PCM_16")
        tensors = bake_single_voice(model, vae_enc, wav_16k)
        for suffix, tensor in tensors.items():
            out_sd[f"{spec.voice_id}.{suffix}"] = tensor
        prefix_len = int(tensors["bk"].shape[3])
        dur_s = round(len(wav_16k) / 16000.0, 2)
        entry = {
            "id": spec.voice_id,
            "name": spec.display_name,
            "persian_name": spec.persian_name,
            "gender": spec.gender,
            "language": "fa-IR",
            "role": spec.role,
            "description": spec.description,
            "tags": list(spec.tags),
            "default_tone": spec.default_tone,
            "license": spec.license,
            "prefix_len": prefix_len,
            "ref_duration_s": dur_s,
            "sculpted": bool(
                abs(spec.pitch_semitones) > 1e-3 or abs(spec.formant_ratio - 1.0) > 1e-3
            ),
        }
        manifest_entries.append(entry)
        print(
            f"[voice-design] Baked '{spec.voice_id}' ({spec.persian_name} | {spec.gender} | {spec.role}) "
            f"dur={dur_s:.2f}s prefix_len={prefix_len}",
            flush=True,
        )

    out_voices_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_voices_path))
    out_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {"voices": manifest_entries}
    if default_voice:
        payload["default_voice"] = default_voice
    if aliases:
        payload["aliases"] = dict(aliases)
    out_manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[voice-design] Saved {len(manifest_entries)} voices ({len(out_sd)} tensors) -> {out_voices_path}", flush=True)
    return manifest_entries
