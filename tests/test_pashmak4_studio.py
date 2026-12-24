"""Unit tests for Pashmak-4 pure-studio admission and dataset integration."""

from __future__ import annotations

import torch

from data.extract_podcast_studio import admit_podcast_rows, parse_rate_limit_wait
from train.dataset import (
    PAUSE_SPLICE_SOURCES,
    STYLE_TRUSTED_SOURCES,
    build_verified_adjacent_prev,
    speaker_key,
)


def _make_row(
    idx: int,
    *,
    speaker: str = "pod:spk_m01",
    dur: float = 8.0,
    asr_logprob: float = -0.02,
    periodicity: float = 0.90,
    fx_max: float = 0.02,
    lead_breath_ms: float = 0.0,
    license_tier: str = "tier_a_owned_clean",
    denoised: bool = False,
    status: str = "review",
) -> dict:
    return {
        "id": f"pod:rec1:{idx:05d}",
        "recording_id": "pod:rec1",
        "clip_index": idx,
        "start_sec": idx * 9.0,
        "end_sec": idx * 9.0 + dur,
        "duration_sec": dur,
        "speaker_id": speaker,
        "gender": "M",
        "text": "سلام دنیا این یک جمله تست استودیویی است",
        "asr_logprob": asr_logprob,
        "periodicity": periodicity,
        "fx_max": fx_max,
        "lead_breath_ms": lead_breath_ms,
        "license_tier": license_tier,
        "denoised": denoised,
        "status": status,
        "is_consecutive": idx > 0,
        "prev_id": f"pod:rec1:{idx - 1:05d}" if idx > 0 else "",
    }


def test_admit_podcast_rows_filters_tails_license_denoised_and_caps_speakers():
    rows = []
    idx = 0
    for s in range(10):
        for _ in range(12):
            rows.append(_make_row(idx, speaker=f"pod:spk_{s:02d}"))
            idx += 1
    for _ in range(60):
        rows.append(_make_row(idx, speaker="pod:dominant"))
        idx += 1
    rows.append(_make_row(idx, denoised=True))
    rows.append(_make_row(idx + 1, license_tier="tier_b_review"))
    rows.append(_make_row(idx + 2, lead_breath_ms=120.0))
    rows.append(_make_row(idx + 3, speaker="pod:tiny_outlier", dur=5.0))
    rows.append(_make_row(idx + 4, asr_logprob=-2.5))
    rows.append(_make_row(idx + 5, periodicity=0.10))
    rows.append(_make_row(idx + 6, fx_max=0.95))

    admitted, report = admit_podcast_rows(
        rows,
        tail_trim_pct=5.0,
        max_lead_breath_ms=0.0,
        min_speaker_sec=60.0,
        max_speaker_share=0.15,
    )
    assert admitted
    assert report["max_speaker_share"] <= 0.1501
    assert report["drops"].get("denoised", 0) == 1
    assert report["drops"].get("license_tier", 0) == 1
    assert report["drops"].get("lead_breath", 0) == 1
    assert all(r["speaker_id"] != "pod:tiny_outlier" for r in admitted)
    assert all(r["asr_logprob"] > -2.5 for r in admitted)


def test_podcast_studio_dataset_pairing_and_adjacent_pairs():
    assert "podcast_studio" in STYLE_TRUSTED_SOURCES
    assert "podcast_studio" in PAUSE_SPLICE_SOURCES

    items = [
        {
            "id": "pod:r1:00001",
            "source": "podcast_studio",
            "speaker": "pod:spk_m01",
            "lang": "fa",
            "latents": torch.zeros((20, 4, 64), dtype=torch.float16),
            "provenance": {"recording_id": "pod:r1", "clip_index": 1, "start_sec": 0.0, "end_sec": 3.2},
        },
        {
            "id": "pod:r1:00002",
            "source": "podcast_studio",
            "speaker": "pod:spk_m01",
            "lang": "fa",
            "latents": torch.zeros((25, 4, 64), dtype=torch.float16),
            "provenance": {"recording_id": "pod:r1", "clip_index": 2, "start_sec": 3.8, "end_sec": 7.8},
        },
        {
            "id": "pod:r1:00003",
            "source": "podcast_studio",
            "speaker": "pod:spk_f01",
            "lang": "fa",
            "latents": torch.zeros((20, 4, 64), dtype=torch.float16),
            "provenance": {"recording_id": "pod:r1", "clip_index": 3, "start_sec": 8.2, "end_sec": 11.4},
        },
    ]
    assert speaker_key(items[0]) == ("podcast_studio", "pod:spk_m01")
    adj, by_src = build_verified_adjacent_prev(items, max_gap_sec=2.5, max_prev_patches=64)
    assert adj == {1: 0}
    assert by_src == {"podcast_studio": 1}


def test_parse_rate_limit_wait():
    assert parse_rate_limit_wait({"Retry-After": "42"}, 0) == 44.0
    assert parse_rate_limit_wait({"RateLimit": '"api";r=0;t=125'}, 0) == 127.0
    assert parse_rate_limit_wait({}, 0) == 15.0
    assert parse_rate_limit_wait({}, 2) == 60.0
