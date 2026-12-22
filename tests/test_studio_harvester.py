"""Unit tests for data.studio_harvester and scripts.build_harvester_notebook."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import signal

from data.recover_neyshekar import fingerprint
from data.studio_harvester import (
    build_blind_and_summary,
    classify_studio,
    is_excluded_text,
    segment_long_audio,
    studio_acoustics,
)
from scripts.build_harvester_notebook import build_notebook


def _harmonic_speech_like(f0: float, dur: float = 3.0, sr: int = 16000, max_freq: float = 7000.0) -> np.ndarray:
    """Create a voiced harmonic signal with speech-like amplitude modulation and pauses."""
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    y = np.zeros_like(t)
    k = 1
    while k * f0 <= max_freq:
        # Gentle spectral rolloff so energy exists both below 3 kHz and in 3.5-7.5 kHz
        amp = 1.0 / (k ** 0.7)
        y += amp * np.sin(2.0 * np.pi * k * f0 * t)
        k += 1
    # Speech-like syllable/pause envelope so contrast_db and snr_proxy_db are high
    env = np.zeros_like(t)
    # 0.35s voiced segments separated by 0.25s quiet gaps (active_share ~ 0.58)
    period = 0.60
    phase = np.mod(t, period)
    voiced = phase < 0.38
    env[voiced] = 0.85 * np.sin(np.pi * phase[voiced] / 0.38) ** 0.4
    out = y * env
    peak = float(np.max(np.abs(out))) + 1e-9
    return (0.6 * out / peak).astype(np.float32)


def test_studio_acoustics_pitch_unbiased_male_and_female():
    male = _harmonic_speech_like(f0=100.0, dur=3.0)
    female = _harmonic_speech_like(f0=220.0, dur=3.0)

    m_metrics = studio_acoustics(male, sr=16000, raw_clip_share=0.0)
    f_metrics = studio_acoustics(female, sr=16000, raw_clip_share=0.0)

    assert m_metrics["f0_hz"] is not None and 90.0 <= m_metrics["f0_hz"] <= 115.0
    assert f_metrics["f0_hz"] is not None and 205.0 <= f_metrics["f0_hz"] <= 235.0
    assert m_metrics["highband_ratio"] >= 0.015
    assert f_metrics["highband_ratio"] >= 0.015

    m_status, m_reason = classify_studio(m_metrics, cer=0.02, strict=True)
    f_status, f_reason = classify_studio(f_metrics, cer=0.02, strict=True)
    assert m_status == "review", f"Male voice rejected unexpectedly: {m_reason} | {m_metrics}"
    assert f_status == "review", f"Female voice rejected unexpectedly: {f_reason} | {f_metrics}"


def test_studio_rejects_narrowband_noisy_and_clipped():
    wide = _harmonic_speech_like(f0=150.0, dur=3.0)
    # Low-pass below 3 kHz (telephone narrowband)
    sos = signal.butter(8, 3000.0, btype="lowpass", fs=16000, output="sos")
    narrow = signal.sosfilt(sos, wide).astype(np.float32)
    n_metrics = studio_acoustics(narrow, sr=16000, raw_clip_share=0.0)
    status, reason = classify_studio(n_metrics, strict=True)
    assert status == "hold"
    assert "highband_ratio" in reason.split(",")

    # Continuous background noise / music bed
    rng = np.random.default_rng(7)
    noisy = (wide + 0.18 * rng.standard_normal(len(wide))).astype(np.float32)
    noisy_m = studio_acoustics(noisy, sr=16000, raw_clip_share=0.0)
    n_status, n_reason = classify_studio(noisy_m, strict=True)
    assert n_status == "hold"
    assert ("snr_proxy_db" in n_reason.split(",")) or ("contrast_db" in n_reason.split(","))

    # Clipped recording
    c_metrics = studio_acoustics(wide, sr=16000, raw_clip_share=0.005)
    c_status, c_reason = classify_studio(c_metrics, strict=True)
    assert c_status == "hold"
    assert "clipping" in c_reason.split(",")


def test_classify_studio_cer_and_inter_asr_gates():
    good = _harmonic_speech_like(f0=165.0, dur=3.0)
    metrics = studio_acoustics(good, sr=16000, raw_clip_share=0.0)

    assert classify_studio(metrics, cer=0.05, inter_asr_cer=0.04, strict=True) == ("review", "")
    st, rsn = classify_studio(metrics, cer=0.12, strict=True)
    assert st == "hold" and "cer" in rsn.split(",")
    st2, rsn2 = classify_studio(metrics, inter_asr_cer=0.09, strict=True)
    assert st2 == "hold" and "inter_asr_cer" in rsn2.split(",")


def test_segment_long_audio_chronological():
    sr = 16000
    chunk = _harmonic_speech_like(f0=160.0, dur=4.0, sr=sr)
    gap = np.zeros(int(0.8 * sr), dtype=np.float32)
    long_wav = np.concatenate([chunk, gap, chunk, gap, chunk])

    segs = segment_long_audio(long_wav, sr=sr, min_s=2.0, max_s=10.0, margin_ms=160, min_silence_ms=300)
    assert len(segs) >= 3
    for i, s in enumerate(segs):
        assert s["segment_idx"] == i
        assert s["start_sec"] < s["end_sec"]
        assert 2.0 <= s["dur"] <= 10.4
        if i > 0:
            assert s["start_sec"] >= segs[i - 1]["start_sec"]


def test_validation_exclusion_and_quarantine(tmp_path: Path):
    val_text = "این یک جمله آزمایشی برای اعتبارسنجی است."
    frozen = {fingerprint(val_text)}
    assert is_excluded_text(val_text, frozen) == "validation_leak"
    assert is_excluded_text("جمله جدید فارسی", frozen, {"جمله جدید فارسی", "جملهجدیدفارسی"}) == "duplicate_text"
    assert is_excluded_text("یک جمله کاملا متفاوت", frozen) is None

    wav = _harmonic_speech_like(f0=180.0, dur=2.0)
    rows = [
        {"id": "c1", "text": "سلام", "dur": 2.0, "status": "review", "reason": "", "approved": False},
        {"id": "c2", "text": "خداحافظ", "dur": 2.0, "status": "hold", "reason": "cer", "approved": False},
    ]
    summary = build_blind_and_summary(tmp_path, rows, [(rows[0], wav)], meta={"source": "unit"})
    assert summary["approved"] == 0
    assert summary["review_clips"] == 1
    assert summary["held_clips"] == 1
    assert (tmp_path / "review_queue.jsonl").is_file()
    assert (tmp_path / "listening.csv").is_file()
    assert (tmp_path / "listening_key.jsonl").is_file()

    # Ensure approved=True raises quarantine error
    bad_rows = [dict(rows[0], approved=True)]
    try:
        build_blind_and_summary(tmp_path / "bad", bad_rows, [], meta={"source": "unit"})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on approved=True quarantine violation")


def test_build_harvester_notebook_valid(tmp_path: Path):
    nb = build_notebook()
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "%cd /kaggle/working" in joined
    assert "tokenizers==0.22.2" in joined
    assert "transformers==4.57.6" in joined
    assert "SOURCE_MODE" in joined
    assert "SECONDARY_ASR" in joined
    assert "STUDIO_STRICT" in joined
    assert "data.studio_harvester" in joined
    out = tmp_path / "nb.ipynb"
    out.write_text(json.dumps(nb))
    assert json.loads(out.read_text())["cells"]
