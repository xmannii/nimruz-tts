"""Unit tests for Pashmak-2.5 upgrades: R5 pronunciation, speed bucketing, HNR filter, and multi-source coverage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from data.extract_latents import classify_speed
from nimruz_tts.fa_pronunciation import contextual, finish_clause
from nimruz_tts.g2p_negara import DEFAULT_NEGARA_DIR, NegaraG2P
from train.dataset import CaramelLatentDataset


def test_r5_pronunciation_rules() -> None:
    assert contextual(["ده", "دقیقه"], 0, "deh") == "dah"
    assert contextual(["این", "ده", "کوچک"], 1, "deh") == "deh"
    assert contextual(["حس", "می‌کنم"], 0, "has") == "hes"
    assert contextual(["دور", "هم"], 0, "dure") == "dowre"
    assert contextual(["دورِ", "میدان"], 0, "doreye") == "dowre"
    assert contextual(["دکمه", "ذخیره"], 0, "dokme") == "dokmeye"
    assert contextual(["گرمایِ", "تابستان"], 0, "garmAyeye") == "garmAye"
    assert contextual(["ششم", "آذر"], 0, "SeSme") == "SeSome"
    assert finish_clause(["فوق‌العاده‌ست", "این"], "foqolAde set in") == "foqolAdest in"


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights unavailable")
def test_r5_negara_end_to_end_fixes() -> None:
    g = NegaraG2P()
    outs = g.convert_batch([
        "فکر کنم ده دقیقه دیر برسم.",
        "الان که گوش می‌دم حس می‌کنم واقعاً شبیه خودمه.",
        "دورِ میدان شلوغ بود، اما خانه ما خیلی دور نیست.",
        "فوق‌العاده‌ست! این بهترین نتیجه‌ای بود.",
        "هی! صدام رو می‌شنوی؟",
        "جلسه ما در تاریخ ۱۴۰۵/۰۹/۲۶ ساعت ۱۵:۳۰ برگزار می‌شود.",
    ], normalize=True, phonemize_latin=True)
    assert "dah daqiqe" in outs[0]
    assert "hes mikonam" in outs[1]
    assert outs[2].startswith("dowre meydAn") and "dur nist" in outs[2]
    assert outs[3].startswith("foqolAdest!")
    assert outs[4].startswith("hey! sedAm")
    assert "SeSome Azar" in outs[5]


def test_speed_bucket_classification() -> None:
    assert classify_speed(8.2) == "slow"
    assert classify_speed(12.5) == "normal"
    assert classify_speed(17.1) == "fast"


def test_dataset_min_hnr_and_multisource_coverage(tmp_path: Path) -> None:
    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Caramel-2 tokenizer not present")

    mana_rows = [
        {"id": "mana:hi", "source": "mana", "speaker": "mana:s0", "lang": "fa", "style": "normal",
         "text": "سلام دنیا", "text_harakat": "", "hnr": 0.82, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
        {"id": "mana:lo", "source": "mana", "speaker": "mana:s0", "lang": "fa", "style": "normal",
         "text": "هوا خوب است", "text_harakat": "", "hnr": 0.41, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
    ]
    yodas_rows = [
        {"id": "yodas:1", "source": "yodas2_sidon", "speaker": "yodas2_sidon:unknown", "lang": "fa", "style": "normal",
         "text": "امروز هوا عالیه", "text_harakat": "", "hnr": 0.75, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
    ]
    en_rows = [
        {"id": "replay:1", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "style": "normal",
         "text": "Hello world.", "text_harakat": "", "hnr": 0.30, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
    ]
    torch.save(mana_rows, tmp_path / "shard_mana_00000.pt")
    torch.save(yodas_rows, tmp_path / "shard_yodas2_sidon_00000.pt")
    torch.save(en_rows, tmp_path / "shard_replay_00000.pt")

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        min_hnr=0.65,
        schedule_size=40,
        ref_audio_prob=0.0,
        pause_splice_prob=0.0,
    )
    ids = {r["id"] for r in ds.items}
    assert ids == {"mana:hi", "yodas:1", "replay:1"}
    assert ds.full_mix is True
    assert len(ds) == 40
