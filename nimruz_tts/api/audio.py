"""Audio encoding, resampling, streaming WAV headers, and mastering utilities."""

from __future__ import annotations

import io
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

NATIVE_SAMPLE_RATE = 48000

MEDIA_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "aac": "audio/aac",
}


def find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if Path(candidate).exists():
            return candidate
    return None


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert mono float32 samples in [-1, 1] to little-endian signed 16-bit PCM bytes."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def float32_to_f32le(audio: np.ndarray) -> bytes:
    """Convert mono float32 samples to little-endian 32-bit float bytes."""
    arr = np.asarray(audio, dtype="<f4")
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr.tobytes()


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling when target_sr differs from orig_sr."""
    arr = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr
    g = math.gcd(orig_sr, target_sr)
    return signal.resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)


def wav_header_streaming(sample_rate: int = NATIVE_SAMPLE_RATE, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Build a 44-byte RIFF/WAVE header with unknown data size for HTTP chunked streaming."""
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    unknown = 0xFFFFFFFF
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        unknown,
        b"WAVE",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,  # PCM format
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        unknown,
    )


def _apply_high_shelf(
    y: np.ndarray,
    rate: int,
    cutoff_hz: float = 9500.0,
    gain_db: float = -3.0,
    slope: float = 0.7,
) -> np.ndarray:
    """Apply a smooth Audio-EQ-Cookbook high-shelf biquad (used for transparent top-end de-fizz)."""
    if rate < int(cutoff_hz * 2.2) or abs(gain_db) < 1e-3:
        return y
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * cutoff_hz / rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = (sin_w0 / 2.0) * math.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a) * alpha

    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha
    return signal.lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], y)


def master_audio(
    audio: np.ndarray,
    rate: int = NATIVE_SAMPLE_RATE,
    target_lufs: float = -16.0,
    voip_conditioning: bool = False,
    defizz: bool = True,
) -> np.ndarray:
    """Apply Caramel-2 style broadcast voice mastering: 72 Hz HPF, +1 dB @ 2.7 kHz EQ, studio de-fizz, -16 LUFS limiter."""
    import pyloudnorm as pyln

    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0 or float(np.max(np.abs(x))) < 0.001:
        return x.astype(np.float32)

    sos = signal.butter(2, 72, btype="highpass", fs=rate, output="sos")
    y = signal.sosfilt(sos, x)
    w = 2.0 * math.pi * 2700.0 / rate
    a = 10.0 ** (1.0 / 40.0)
    alpha = math.sin(w) / 1.6
    mid = -2.0 * math.cos(w)
    y = signal.lfilter(
        [1.0 + alpha * a, mid, 1.0 - alpha * a],
        [1.0 + alpha / a, mid, 1.0 - alpha / a],
        y,
    )
    if defizz and rate >= 36000:
        # Gently tame AudioVAE V2 / flow-matching high-frequency speech-gated hiss (9.5-24 kHz)
        # while keeping 0-8 kHz Persian voice body and sibilance 100% transparent.
        y = _apply_high_shelf(y, rate=rate, cutoff_hz=9500.0, gain_db=-3.0, slope=0.7)
        lp_sos = signal.butter(2, 15500.0, btype="lowpass", fs=rate, output="sos")
        y = signal.sosfilt(lp_sos, y)

    if voip_conditioning:
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            scale = min(1.0, 0.80 / max(float(np.max(np.abs(y))), 1e-9))
            fmt = ["-f", "f32le", "-ar", str(rate), "-ac", "1"]
            ff = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"]
            enc = subprocess.check_output(
                ff
                + fmt
                + [
                    "-i",
                    "-",
                    "-c:a",
                    "libopus",
                    "-application",
                    "voip",
                    "-b:a",
                    "48k",
                    "-frame_duration",
                    "20",
                    "-vbr",
                    "on",
                    "-f",
                    "ogg",
                    "-",
                ],
                input=(y * scale).astype("<f4").tobytes(),
            )
            dec = subprocess.check_output(
                ff + ["-f", "ogg", "-c:a", "libopus", "-i", "-"] + fmt + ["-"],
                input=enc,
            )
            y = np.frombuffer(dec, "<f4").astype(np.float64)[: len(y)] / scale

    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))
    with np.errstate(divide="ignore", invalid="ignore"):
        before = float(pyln.Meter(rate).integrated_loudness(padded))
    gain = min(24.0, target_lufs - before) if (np.isfinite(before) and before > -55.0) else 0.0
    size = max(1, rate // 1000)
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), size))
    ceiling = 10.0 ** (-1.35 / 20.0)
    out = y
    for _ in range(3):
        factor = 10.0 ** (gain / 20.0)
        trim = np.minimum(0.0, 20.0 * np.log10(ceiling / np.maximum(peaks * factor, 1e-9)))
        if trim.min() < 0.0:
            held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
            smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
            env = np.interp(np.arange(len(y)) / size, np.arange(len(smooth)), smooth)
            out = y * (10.0 ** ((gain + env) / 20.0))
        else:
            out = y * factor
        out_pad = np.pad(out, (0, max(0, round(rate * 0.4) - len(out))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyln.Meter(rate).integrated_loudness(out_pad))
        if (
            not np.isfinite(after)
            or not np.isfinite(before)
            or before <= -55.0
            or gain >= 24.0
            or (target_lufs - after) < 0.06
        ):
            break
        gain = min(24.0, gain + target_lufs - after)
    peak = float(np.max(np.abs(out)))
    if peak > ceiling:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


def _find_speech_onset_frame(
    rms: np.ndarray,
    peak: float,
    frame_ms: float = 5.0,
    threshold_db: float = -38.0,
    valley_db: float = -34.0,
    max_click_ms: float = 95.0,
    min_valley_ms: float = 20.0,
    min_sustained_ms: float = 70.0,
    max_scan_ms: float = 750.0,
) -> int:
    """Find true speech start frame, skipping isolated leading vocoder pops and mouth-opening clicks.

    Walks leading bursts in the opening window (up to 750 ms). A leading island is treated as a
    mouth click / lip-smack / cold-start pop ONLY when it is short (<= 95 ms), noticeably quieter
    than the utterance peak (or <= 65 ms), and separated by a clear low-energy valley (>= 20 ms
    below valley_db) from a later sustained speech region (>= 70 ms). Real initial consonants
    flowing into vowels have no valley and are never clipped.
    """
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = np.flatnonzero(rms >= thresh)
    if active.size == 0:
        return 0

    first_active = int(active[0])
    n_frames = len(rms)
    max_scan = min(n_frames, int(round(max_scan_ms / frame_ms)))
    max_click_frames = max(1, int(round(max_click_ms / frame_ms)))
    min_valley_frames = max(1, int(round(min_valley_ms / frame_ms)))
    min_sustained_frames = max(1, int(round(min_sustained_ms / frame_ms)))
    valley_thresh = peak * (10.0 ** (valley_db / 20.0))

    # Build contiguous islands above valley_thresh in the opening scan window
    above = rms[:max_scan] >= valley_thresh
    islands: list[tuple[int, int]] = []
    i = 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            islands.append((i, j))
            i = j
        else:
            i += 1

    if len(islands) < 2:
        return first_active

    def _sustained_len(start_f: int) -> int:
        k = start_f
        while k < n_frames and rms[k] >= valley_thresh:
            k += 1
        return k - start_f

    # Skip consecutive leading mouth-clicks/pops until the first true speech island
    speech_idx = 0
    while speech_idx + 1 < len(islands):
        s0, e0 = islands[speech_idx]
        s1, _e1 = islands[speech_idx + 1]
        burst_len = e0 - s0
        valley_len = s1 - e0
        burst_peak = float(np.max(rms[s0:e0])) if e0 > s0 else 0.0
        # Check if any later island in the opening window is sustained speech
        has_sustained_ahead = any(
            _sustained_len(isl_s) >= min_sustained_frames
            for isl_s, _ in islands[speech_idx + 1 :]
        )
        # Mouth clicks / lip-smacks are short (<=95ms) and quieter than peak speech (or <=65ms)
        is_click_level = (burst_peak < peak * 0.35) or (burst_len * frame_ms <= 65.0)
        if (
            burst_len <= max_click_frames
            and valley_len >= min_valley_frames
            and is_click_level
            and has_sustained_ahead
        ):
            speech_idx += 1
        else:
            break

    if speech_idx == 0:
        return first_active

    prev_end = islands[speech_idx - 1][1]
    target_start = islands[speech_idx][0]
    for k in range(max(prev_end, target_start - 3), min(n_frames, target_start + 1)):
        if rms[k] >= thresh:
            return k
    return target_start


def trim_chunk_edges(
    audio: np.ndarray,
    rate: int = NATIVE_SAMPLE_RATE,
    threshold_db: float = -38.0,
    keep_lead_ms: float = 18.0,
    keep_tail_ms: float = 40.0,
    fade_ms: float = 14.0,
    trim_tail: bool = True,
) -> np.ndarray:
    """Trim dead silence + isolated pre-speech mouth clicks/pops and apply click-free raised-cosine fades."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.reshape(-1)
    if x.size == 0:
        return x

    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return x

    frame_ms = 5.0
    frame_len = max(1, int(round(rate * (frame_ms / 1000.0))))  # 5 ms frames
    n_frames = x.size // frame_len
    if n_frames > 4:
        framed = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
        thresh = peak * (10.0 ** (threshold_db / 20.0))
        active = np.flatnonzero(rms >= thresh)
        if active.size > 0:
            onset_frame = _find_speech_onset_frame(
                rms, peak=peak, frame_ms=frame_ms, threshold_db=threshold_db
            )
            lead_samples = int(round(rate * keep_lead_ms / 1000.0))
            start = max(0, onset_frame * frame_len - lead_samples)
            if trim_tail:
                tail_samples = int(round(rate * keep_tail_ms / 1000.0))
                end = min(x.size, (int(active[-1]) + 1) * frame_len + tail_samples)
            else:
                end = x.size
            if end > start:
                x = x[start:end]

    out = x.copy()
    fade_n = min(int(round(rate * fade_ms / 1000.0)), out.size // 4)
    if fade_n > 1:
        ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))).astype(np.float32)
        out[:fade_n] *= ramp
        if trim_tail:
            out[-fade_n:] *= ramp[::-1]
    return out


def _active_rms(audio: np.ndarray, rate: int = NATIVE_SAMPLE_RATE) -> float:
    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0:
        return 0.0
    frame_len = max(1, int(round(rate * 0.02)))
    n_frames = x.size // frame_len
    if n_frames == 0:
        return float(np.sqrt(np.mean(x * x) + 1e-12))
    framed = x[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-5:
        return 0.0
    active = rms[rms >= peak_rms * 0.15]
    return float(np.median(active)) if active.size > 0 else float(np.median(rms))


def stitch_audio_chunks(
    chunks: Sequence[np.ndarray],
    pauses_ms: Sequence[int],
    rate: int = NATIVE_SAMPLE_RATE,
    level_match: bool = True,
    max_gain_db: float = 4.5,
) -> np.ndarray:
    """Seamlessly join synthesized chunks with edge trimming, RMS leveling, and natural pauses."""
    valid_pairs = [
        (np.asarray(c, dtype=np.float32).reshape(-1), int(pauses_ms[i]) if i < len(pauses_ms) else 0)
        for i, c in enumerate(chunks)
        if np.asarray(c).size > 0
    ]
    if not valid_pairs:
        return np.zeros(0, dtype=np.float32)
    if len(valid_pairs) == 1:
        return trim_chunk_edges(valid_pairs[0][0], rate=rate)

    trimmed = [trim_chunk_edges(wav, rate=rate) for wav, _ in valid_pairs]

    if level_match:
        rms_vals = [_active_rms(w, rate=rate) for w in trimmed]
        positive = [r for r in rms_vals if r > 1e-4]
        if len(positive) >= 2:
            target_rms = float(np.median(positive))
            lo_gain = 10.0 ** (-max_gain_db / 20.0)
            hi_gain = 10.0 ** (max_gain_db / 20.0)
            leveled = []
            for wav, r in zip(trimmed, rms_vals):
                if r > 1e-4:
                    gain = min(hi_gain, max(lo_gain, target_rms / r))
                    # Avoid clipping prior to mastering
                    peak = float(np.max(np.abs(wav)))
                    if peak * gain > 0.96:
                        gain = 0.96 / max(peak, 1e-9)
                    leveled.append((wav * gain).astype(np.float32))
                else:
                    leveled.append(wav)
            trimmed = leveled

    parts = []
    for idx, (wav, (_, pause_ms)) in enumerate(zip(trimmed, valid_pairs)):
        parts.append(wav)
        if idx + 1 < len(trimmed) and pause_ms > 0:
            gap_n = int(round(rate * pause_ms / 1000.0))
            if gap_n > 0:
                parts.append(np.zeros(gap_n, dtype=np.float32))
    return np.concatenate(parts)


def _atempo_chain(speed: float) -> str:
    """Build valid ffmpeg atempo filter chain (each stage in [0.5, 2.0])."""
    factors = []
    rem = float(speed)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.4f}" for f in factors)


def _encode_via_ffmpeg(audio: np.ndarray, sample_rate: int, fmt: str, speed: float = 1.0) -> bytes:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg is required to encode format={fmt!r} (or speed != 1.0)")

    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "-",
    ]
    if abs(speed - 1.0) > 1e-3:
        cmd.extend(["-filter:a", _atempo_chain(speed)])

    if fmt == "mp3":
        cmd.extend(["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "-"])
    elif fmt == "opus":
        cmd.extend(["-c:a", "libopus", "-b:a", "64k", "-application", "voip", "-f", "ogg", "-"])
    elif fmt == "aac":
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-f", "adts", "-"])
    elif fmt == "flac":
        cmd.extend(["-c:a", "flac", "-f", "flac", "-"])
    elif fmt == "wav":
        cmd.extend(["-c:a", "pcm_s16le", "-f", "wav", "-"])
    elif fmt == "pcm":
        cmd.extend(["-c:a", "pcm_s16le", "-f", "s16le", "-"])
    else:
        raise ValueError(f"Unsupported audio format: {fmt!r}")

    proc = subprocess.run(
        cmd,
        input=np.asarray(audio, dtype="<f4").tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg encoding failed ({fmt}): {err}")
    return proc.stdout


def encode_audio(
    audio: np.ndarray,
    orig_sr: int,
    fmt: str,
    target_sr: Optional[int] = None,
    speed: float = 1.0,
) -> Tuple[bytes, str]:
    """Encode mono float32 waveform into the requested container/codec format."""
    if fmt not in MEDIA_TYPES:
        raise ValueError(f"Unsupported audio format {fmt!r}. Choose from: {', '.join(MEDIA_TYPES)}")

    sr = target_sr or orig_sr
    wav = resample_audio(audio, orig_sr, sr)
    needs_tempo = abs(speed - 1.0) > 1e-3

    if fmt == "pcm" and not needs_tempo:
        return float32_to_pcm16(wav), MEDIA_TYPES["pcm"]

    if fmt == "wav" and not needs_tempo:
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue(), MEDIA_TYPES["wav"]

    if fmt == "flac" and not needs_tempo:
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="FLAC", subtype="PCM_16")
        return buf.getvalue(), MEDIA_TYPES["flac"]

    data = _encode_via_ffmpeg(wav, sr, fmt, speed=speed)
    return data, MEDIA_TYPES[fmt]
