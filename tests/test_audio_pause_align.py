"""Unit tests for Apache-2.0 audio-grounded pause alignment, G2P-v5 manifest wiring, and Phase 2 hooks."""

from __future__ import annotations

import numpy as np

from data.audio_pause_align import (
    WordSpan,
    insert_audio_pauses_into_text,
    measure_acoustic_pause_sec,
    viterbi_ctc_align,
)
from data.phonemize_manifests import check_label
from train.dataset import (
    PAUSE_SPLICE_SOURCES,
    STYLE_TRUSTED_SOURCES,
    build_verified_adjacent_prev,
    speaker_key,
)


def test_viterbi_ctc_align_exact_word_boundaries():
    # Vocab: 0=blank, 1='a', 2='b', 3='|'
    T, V = 20, 4
    log_probs = np.full((T, V), -10.0, dtype=np.float32)
    log_probs[:, 0] = -0.05  # mostly blank
    # Token 1 ('a') at frames 2..4, space '|' at frame 9, token 2 ('b') at frames 14..16
    for t in (2, 3):
        log_probs[t, 0] = -10.0
        log_probs[t, 1] = -0.05
    log_probs[9, 0] = -10.0
    log_probs[9, 3] = -0.05
    for t in (14, 15):
        log_probs[t, 0] = -10.0
        log_probs[t, 2] = -0.05

    spans = viterbi_ctc_align(log_probs, [1, 3, 2], blank_id=0)
    assert spans is not None
    assert len(spans) == 3
    assert spans[0] == (2, 4)
    assert spans[1] == (9, 10)
    assert spans[2] == (14, 16)


def test_audio_pause_insertion_matches_physical_silence_only():
    sr = 16000
    t_all = np.arange(int(3.2 * sr), dtype=np.float32) / sr
    wav = np.zeros_like(t_all)
    # Word 0: 0.05 - 0.45s
    wav[int(0.05 * sr) : int(0.45 * sr)] = 0.5 * np.sin(2 * np.pi * 200 * t_all[: int(0.40 * sr)])
    # Word 1: 0.47 - 0.85s (0.02s gap -> NO pause)
    wav[int(0.47 * sr) : int(0.85 * sr)] = 0.5 * np.sin(2 * np.pi * 220 * t_all[: int(0.38 * sr)])
    # Real 260ms pause: 0.85 - 1.11s -> comma '،'
    # Word 2: 1.11 - 1.50s
    wav[int(1.11 * sr) : int(1.50 * sr)] = 0.5 * np.sin(2 * np.pi * 210 * t_all[: int(0.39 * sr)])
    # Real 550ms pause: 1.50 - 2.05s -> '<p:500>'
    # Word 3: 2.05 - 2.60s
    wav[int(2.05 * sr) : int(2.60 * sr)] = 0.5 * np.sin(2 * np.pi * 190 * t_all[: int(0.55 * sr)])

    words = ["راستش", "دیروز", "رفتم", "خونه"]
    spans = [
        WordSpan("راستش", 0.05, 0.45),
        WordSpan("دیروز", 0.47, 0.85),
        WordSpan("رفتم", 1.11, 1.50),
        WordSpan("خونه", 2.05, 2.60),
    ]
    assert measure_acoustic_pause_sec(wav, 0.85, 1.11, sr=sr) >= 0.22
    assert measure_acoustic_pause_sec(wav, 1.50, 2.05, sr=sr) >= 0.50

    out, stats = insert_audio_pauses_into_text(words, spans, wav, sr=sr)
    assert out == "راستش دیروز، رفتم <p:500> خونه."
    assert stats["commas"] == 1 and stats["p500"] == 1

    # Stretched vowel (loud audio during supposed CTC gap) must NOT insert a comma
    wav_loud = np.full_like(wav, 0.5)
    out_loud, stats_loud = insert_audio_pauses_into_text(words, spans, wav_loud, sr=sr)
    assert out_loud == "راستش دیروز رفتم خونه."
    assert stats_loud["commas"] == 0 and stats_loud["p500"] == 0

    # DeepSeek hybrid fusion: mid-clip sentence break + pause -> '. <p:500>', un-paused comma ignored,
    # unpunctuated 260ms hesitation -> '<p:200>', and incomplete clause omits fake terminal period
    ds_marks = {"0": "،", "2": "."}  # word 0 has 0.02s gap (dropped!), word 2 has 0.55s pause -> '. <p:500>'
    out_hyb, stats_hyb = insert_audio_pauses_into_text(words, spans, wav, sr=sr, deepseek_marks=ds_marks)
    assert out_hyb == "راستش دیروز <p:200> رفتم. <p:500> خونه"
    assert stats_hyb == {"commas": 0, "p200": 1, "p500": 1, "sent_ends": 1}


def test_question_terminal_and_pause_tag_check_label():
    sr = 16000
    wav = np.full(int(1.5 * sr), 0.4, dtype=np.float32)
    words = ["چرا", "دیر", "اومدی"]
    spans = [WordSpan("چرا", 0.1, 0.4), WordSpan("دیر", 0.42, 0.7), WordSpan("اومدی", 0.72, 1.2)]
    out, _ = insert_audio_pauses_into_text(words, spans, wav, sr=sr)
    assert out == "چرا دیر اومدی؟"

    # Multiple <p:500> tags must not trip check_label word-count guard
    raw = "سلام <p:500> خوبی <p:500> چطوری؟"
    phones = "salAm <p:500> xubi <p:500> Cetori?"
    assert check_label(raw, phones, phonemize_latin=True)


def test_podcast_studio_p2_dataset_hooks():
    assert "podcast_studio_p2" in STYLE_TRUSTED_SOURCES
    assert "podcast_studio_p2" in PAUSE_SPLICE_SOURCES
    items = [
        {
            "id": "pod:ep1:1",
            "source": "podcast_studio_p2",
            "speaker": "pod:spk_m1",
            "lang": "fa",
            "n_patches": 20,
            "provenance": {"recording_id": "ep1", "clip_index": 1, "start_sec": 0.0, "end_sec": 3.2},
        },
        {
            "id": "pod:ep1:2",
            "source": "podcast_studio_p2",
            "speaker": "pod:spk_m1",
            "lang": "fa",
            "n_patches": 22,
            "provenance": {"recording_id": "ep1", "clip_index": 2, "start_sec": 3.5, "end_sec": 7.0},
        },
    ]
    assert speaker_key(items[0]) == ("podcast_studio_p2", "pod:spk_m1")
    adj, by_src = build_verified_adjacent_prev(items, allowed_sources=["podcast_studio_p2"])
    assert adj == {1: 0}
    assert by_src == {"podcast_studio_p2": 1}
