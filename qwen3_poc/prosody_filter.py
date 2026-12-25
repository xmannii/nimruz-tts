"""Prosody-stability (anti-spike) audio filter & clean raw-Persian punctuation applier.

Used by `qwen3_poc/prepare_data.py` to:
  1. Reject theatrical / shouting / dramatic acting clips with extreme mid-utterance
     volume or pitch jumps, so Qwen3-TTS learns a calm, steady, conversational delivery.
  2. Apply DeepSeek word-exact punctuation marks (`،`, `.`, `؟`, `!`) directly onto
     normalized raw Persian text (ZERO G2P, ZERO custom `<p:...>` tags).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

_ALLOWED_MARKS = frozenset({"،", ".", "؟", "!", "؛", ":"})


def measure_prosody_stability(wav: np.ndarray, sr: int = 24000) -> Dict[str, float]:
    """Measure within-clip RMS dynamic range (dB) and voiced F0 excursion ratio.

    Returns:
        dict with:
          - rms_range_db: p95 - p50 of active-speech 25ms frame RMS in dB
          - f0_ratio: p95 / p50 of voiced frame pitch (autocorrelation F0 in 70-420 Hz)
          - active_ratio: fraction of 25ms frames above speech floor
          - peak: max absolute sample amplitude
    """
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < int(sr * 0.4):
        return {"rms_range_db": 99.0, "f0_ratio": 9.9, "active_ratio": 0.0, "peak": 0.0}

    peak = float(np.max(np.abs(x)))
    if peak < 1e-4:
        return {"rms_range_db": 99.0, "f0_ratio": 9.9, "active_ratio": 0.0, "peak": peak}

    win = max(1, int(round(sr * 0.025)))
    hop = max(1, int(round(sr * 0.015)))
    n_frames = 1 + max(0, (x.size - win) // hop)
    if n_frames < 8:
        return {"rms_range_db": 99.0, "f0_ratio": 9.9, "active_ratio": 0.0, "peak": peak}

    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    # Anchor speech floor to median/p60 energy (NOT rms_max, which a shouting spike inflates!)
    speech_floor = max(0.006, float(np.percentile(rms, 60)) * 0.25)
    active_mask = rms >= speech_floor
    active_ratio = float(np.mean(active_mask))
    active_rms = rms[active_mask]
    if active_rms.size < 6:
        return {"rms_range_db": 99.0, "f0_ratio": 9.9, "active_ratio": active_ratio, "peak": peak}

    rms_db = 20.0 * np.log10(active_rms + 1e-9)
    rms_range_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 50))

    # Fast vectorized autocorrelation F0 on active frames (70 Hz .. 420 Hz)
    min_lag = max(1, int(sr // 420))
    max_lag = min(win - 2, int(sr // 70))
    f0s = []
    if max_lag > min_lag + 2:
        # Subsample every 2nd active frame for speed (~30ms stride)
        voiced_frames = frames[active_mask][::2]
        for fr in voiced_frames:
            fr0 = fr - float(np.mean(fr))
            e0 = float(np.dot(fr0, fr0))
            if e0 < 1e-7:
                continue
            ac = np.correlate(fr0, fr0, mode="full")[win - 1 :]
            seg = ac[min_lag : max_lag + 1]
            best_i = int(np.argmax(seg))
            corr = float(seg[best_i]) / (e0 + 1e-12)
            if corr >= 0.45:
                f0s.append(float(sr) / float(min_lag + best_i))

    if len(f0s) >= 6:
        arr_f0 = np.asarray(f0s, dtype=np.float64)
        p50 = float(np.percentile(arr_f0, 50))
        p95 = float(np.percentile(arr_f0, 95))
        f0_ratio = (p95 / p50) if p50 > 1.0 else 1.0
    else:
        f0_ratio = 1.0

    return {
        "rms_range_db": round(rms_range_db, 3),
        "f0_ratio": round(f0_ratio, 3),
        "active_ratio": round(active_ratio, 3),
        "peak": round(peak, 4),
    }


def is_prosody_stable(
    stats: Dict[str, float],
    *,
    max_rms_range_db: float = 13.5,
    max_f0_ratio: float = 1.75,
    min_active_ratio: float = 0.25,
) -> Tuple[bool, str]:
    """Return `(True, 'ok')` if clip is calm & steady, else `(False, reason)`."""
    if stats["active_ratio"] < min_active_ratio:
        return False, "low_speech_density"
    if stats["rms_range_db"] > max_rms_range_db:
        return False, "rms_spike"
    if stats["f0_ratio"] > max_f0_ratio:
        return False, "f0_spike"
    return True, "ok"


def apply_deepseek_punctuation(text: str, marks: Dict[str, str] | None) -> str:
    """Attach DeepSeek word-exact punctuation marks onto whitespace-delimited Persian words.

    ``marks`` maps stringified 0-based word index (e.g. ``"5"``) to a single mark
    (``،``, ``.``, ``؟``, ``!``). Words that already end in punctuation are preserved.
    """
    words = text.strip().split()
    if not words:
        return ""
    if not marks:
        out = " ".join(words)
        return out if out[-1] in ".؟!…" else (out + ".")

    rebuilt = []
    for idx, w in enumerate(words):
        m = str(marks.get(str(idx), "")).strip()
        if m and m in _ALLOWED_MARKS and not w.endswith(tuple(_ALLOWED_MARKS)):
            rebuilt.append(w + m)
        else:
            rebuilt.append(w)
    out = " ".join(rebuilt)
    if out and out[-1] not in ".؟!…":
        out += "."
    return out
