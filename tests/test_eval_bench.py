"""Tests for the sealed 50-prompt Persian benchmark and scoring metrics."""

from pathlib import Path

import numpy as np

from nimruz_tts.eval_bench import compute_hnr, load_prompts, wer_cer
from nimruz_tts.textnorm import normalize_for_tts

PROMPTS_PATH = Path(__file__).resolve().parent.parent / "eval/prompts_fa_50.jsonl"


def test_sealed_benchmark_completeness():
    prompts = load_prompts(PROMPTS_PATH)
    assert len(prompts) == 50

    ids = [p["id"] for p in prompts]
    assert len(set(ids)) == 50, "Duplicate prompt IDs"

    cats = {p["category"] for p in prompts}
    assert cats == {"conversational", "formal", "ezafe_homograph", "numbers_dates", "pause_hesitation", "tones"}

    tones = {p["tone"] for p in prompts}
    assert tones == {"normal", "thinking", "happy", "excited", "serious", "shout"}

    # Ensure every prompt normalizes cleanly to non-empty text
    for p in prompts:
        norm = normalize_for_tts(p["text"])
        assert len(norm) >= 10
        for tag in ("<p:200>", "<p:500>", "<p:900>"):
            if tag in p["text"]:
                assert tag in norm, f"Pause tag {tag} lost in {p['id']}"


def test_wer_cer_metrics():
    wer, cer = wer_cer("سلام! <p:500> کتابِ من روی میز است.", "سلام کتاب من روی میز است")
    assert wer == 0.0
    assert cer == 0.0

    wer2, cer2 = wer_cer("امروز هوا خوب است", "امروز هوا بد است")
    assert abs(wer2 - 0.25) < 1e-6
    assert 0.0 < cer2 < 0.3


def test_hnr_distinguishes_tone_from_noise():
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    # Clean harmonic signal (200 Hz fundamental + harmonics)
    voiced = 0.3 * (np.sin(2 * np.pi * 200 * t) + 0.5 * np.sin(2 * np.pi * 400 * t))
    rng = np.random.default_rng(0)
    noise = (0.3 * rng.standard_normal(sr)).astype(np.float32)
    # Biased autocorrelation over a 30 ms window at 200 Hz (5 ms period) peaks at (30-5)/30 = 0.833
    assert compute_hnr(voiced, sr) > 0.80
    assert compute_hnr(noise, sr) < 0.35
