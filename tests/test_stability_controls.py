"""Regression cases from Pashmak-3's label and continuation audits."""
import json
from pathlib import Path

import numpy as np
import pytest

from nimruz_tts.api.config import APISettings
from nimruz_tts.api.frontend import TextChunk, TextFrontend
from nimruz_tts.api.service import TTSService
from nimruz_tts.ezafe_head import ezafe_candidates, is_protected_boundary, word_byte_spans


@pytest.mark.parametrize("word", ["بر", "برخی", "بعضی", "بتوانند", "یکی‌از", "اینکه", "چراکه", "به‌ویژه", "نیز"])
def test_keep_base_function_word(word):
    text = word + " افراد"
    assert is_protected_boundary(text, word_byte_spans(text), 0)


def test_protect_lexical_vowels_and_signed_temperature():
    for w, ph in [("منابع", "manAbe"), ("مایع", "mAye"), ("موقع", "moqe")]:
        assert ezafe_candidates(w, ph) is None
    assert ezafe_candidates("کتاب", "ketAbe") == ("ketAb", "ketAbe", True)
    assert ezafe_candidates("ریشه", "rishe") == ("rishe", "risheye", False)
    assert ezafe_candidates("اندیشه", "andishe") == ("andishe", "andisheye", False)
    assert ezafe_candidates("ماه", "mAhe") == ("mAh", "mAhe", True)
    temp = "دمای اتاق منفی چهار"
    other = "دمای اتاق خواب"
    assert is_protected_boundary(temp, word_byte_spans(temp), 1)
    assert not is_protected_boundary(other, word_byte_spans(other), 1)


@pytest.mark.parametrize(("setting", "used"), [(None, True), ("off", False), ("on", True)])
def test_buffered_history_switch(monkeypatch, setting, used):
    if setting is None:
        monkeypatch.delenv("PASHMAK_ENABLE_CONTINUATION", raising=False)
    else:
        monkeypatch.setenv("PASHMAK_ENABLE_CONTINUATION", setting)

    class Backend:
        sample_rate = 48000
        def synthesize_with_patches(self):
            raise AssertionError("stubbed")

    service = TTSService(APISettings.from_env(), Backend(), TextFrontend(), None)
    history = []
    def record(**kwargs):
        history.append((kwargs["prev_text"], kwargs["prev_patches"] is not None))
        return np.ones(4800, dtype=np.float32) * 0.1, np.zeros((1, 8, 64))
    monkeypatch.setattr(service, "_synthesize_chunk_guarded", record)
    chunks = [(TextChunk("سلام"), "salAm"), (TextChunk("رفیق"), "rafiq")]
    service._synthesize_sync(chunks, "test", "normal", 10, 1, 42, "cosine125_180", False)
    assert history == [(None, False), ("salAm" if used else None, used)]


def test_notebook_has_ezafe_dependency():
    nb = json.loads(Path("kaggle/02_train_caramel2_fa.ipynb").read_text())
    assert "nimruz_tts-ezafe_head-py" in {c["id"] for c in nb["cells"]}
