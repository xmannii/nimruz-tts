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
    assert contextual(["دور", "هم"], 0, "dure") == "dore"
    assert contextual(["دورِ", "میدان"], 0, "doreye") == "dore"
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
    assert outs[2].startswith("dore meydAn") and "dur nist" in outs[2]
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

    # Test exclude_sources (e.g. excluding yodas2_sidon)
    ds_no_yodas = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        min_hnr=0.65,
        exclude_sources=["yodas2_sidon"],
        schedule_size=40,
        ref_audio_prob=0.0,
        pause_splice_prob=0.0,
    )
    assert {r["id"] for r in ds_no_yodas.items} == {"mana:hi", "replay:1"}


def test_r6_pronunciation_and_cv22_speaker_key() -> None:
    from train.dataset import speaker_key

    assert contextual(["آشنا", "می‌شی"], 0, "AshenA") == "ASnA"
    assert contextual(["بدون", "شکر"], 0, "beduneye") == "bedune"
    assert contextual(["کیلوهرتز", "فارسی"], 0, "kilohartze") == "kilohertze"
    assert contextual(["به‌طور", "کامل"], 0, "beture") == "betore"
    assert contextual(["می‌رسد"], 0, "mirasad") == "miresad"
    assert contextual(["خوشحال", "شدم"], 0, "xoSAl") == "xoShAl"
    assert contextual(["کی", "بیای"], 0, "ki") == "key"

    cv_hex = "c40ad09a4e7bca83f4778abf62adb590a353c71083e7752c1c957733e9d5bf2a"
    assert speaker_key({"source": "cv22_sidon", "speaker": f"cv22_sidon:{cv_hex}"}) == ("cv22_sidon", f"cv22_sidon:{cv_hex}")
    assert speaker_key({"source": "cv22_sidon", "speaker": "cv22_sidon:sh2"}) is None
    assert speaker_key({"source": "yodas2_sidon", "speaker": "yodas2_sidon:unknown"}) is None


def test_apply_init_checkpoint_auto_merges_lora_into_full_model() -> None:
    import torch.nn as nn
    from nimruz_tts.lora import LoRALinear, apply_init_checkpoint

    torch.manual_seed(0)
    src_base = nn.Linear(8, 6, bias=False)
    init_w = src_base.weight.detach().clone()
    lora = LoRALinear(src_base, r=4, alpha=8.0, trainable_dtype=torch.float32)
    with torch.no_grad():
        lora.lora_A.normal_(0, 0.1)
        lora.lora_B.normal_(0, 0.1)
    expected = init_w + (lora.lora_B @ lora.lora_A) * (8.0 / 4.0)

    state = {
        "proj.lora_A": lora.lora_A.detach().clone(),
        "proj.lora_B": lora.lora_B.detach().clone(),
        "head.weight": torch.full((4, 6), 0.25),
    }

    target = nn.Module()
    target.proj = nn.Linear(8, 6, bias=False)
    target.head = nn.Linear(6, 4, bias=False)
    with torch.no_grad():
        target.proj.weight.copy_(init_w)
        target.head.weight.zero_()

    direct, merged = apply_init_checkpoint(target, state, lora_r=4, lora_alpha=8.0)
    assert direct == 1 and merged == 1
    assert torch.allclose(target.proj.weight, expected, atol=1e-6)
    assert torch.allclose(target.head.weight, torch.full((4, 6), 0.25), atol=1e-6)


def test_speaker_balance_cap_and_recording_id_guard(tmp_path: Path) -> None:
    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Caramel-2 tokenizer not present")

    # 80 Mana clips (1 speaker) vs 20 Neyshekar clips (10 speakers) + 5 replay
    mana = [
        {"id": f"m:{i}", "source": "mana", "speaker": "mana:s0", "lang": "fa", "style": "normal",
         "text": f"سلام {i}", "text_harakat": "", "hnr": 0.85, "latents": torch.zeros((6, 4, 64), dtype=torch.float16)}
        for i in range(80)
    ]
    ney = [
        {"id": f"n:{i}", "source": "neyshekar", "speaker": f"neyshekar:{i % 10}", "recording_id": f"rec_{i % 2}",
         "lang": "fa", "style": "normal", "text": f"متن {i}", "text_harakat": "", "hnr": 0.80,
         "latents": torch.zeros((6, 4, 64), dtype=torch.float16)}
        for i in range(20)
    ]
    en = [
        {"id": f"e:{i}", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "style": "normal",
         "text": f"Hi {i}", "text_harakat": "", "hnr": 0.80, "latents": torch.zeros((6, 4, 64), dtype=torch.float16)}
        for i in range(5)
    ]
    torch.save(mana, tmp_path / "shard_mana_00000.pt")
    torch.save(ney, tmp_path / "shard_neyshekar_00000.pt")
    torch.save(en, tmp_path / "shard_replay_00000.pt")

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        max_speaker_share=0.20,
        schedule_size=200,
        ref_audio_prob=0.0,
        pause_splice_prob=0.0,
    )
    mana_draws = sum(1 for i in ds.index_map if ds.items[i]["source"] == "mana")
    fa_draws = sum(1 for i in ds.index_map if ds.items[i]["source"] != "caramel2_replay")
    # Post-cap fixed point: 20 Neyshekar + 5 Mana per pass -> Mana is strictly <= 20% of Persian draws (~38/190)!
    assert mana_draws / fa_draws <= 0.22
    assert mana_draws < 45

    # Verify same-recording guard prevents ref from sharing recording_id with target
    ney_idx = next(i for i, r in enumerate(ds.items) if r["source"] == "neyshekar")
    # Every speaker i%10 has 2 clips with SAME recording_id (since i%2 == (i%10)%2), so picker must return None!
    assert ds._pick_same_speaker_other(ney_idx) is None


def test_full_model_merge_forward_equivalence() -> None:
    """Verify auto-merged --full-model reproduces unmerged R4 LoRA model forward outputs exactly."""
    from nimruz_tts.lora import apply_caramel_hybrid_lora, apply_init_checkpoint, extract_trainable_state_dict
    from nimruz_tts.model_torch import CaramelTorchModel

    tiny_cfg = {
        "patch_size": 4, "feat_dim": 8, "max_length": 128, "fsq_dim": 16, "fsq_scale": 9,
        "backbone": {
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_layers": 2,
            "num_heads": 2, "num_kv_heads": 2, "head_dim": 16, "rms_eps": 1e-5, "rope_theta": 10000,
            "max_pos": 128, "rope_orig_max_pos": 128,
            "rope_short_factor": [1.0] * 8, "rope_long_factor": [1.0] * 8,
            "residual_layers": 1, "residual_no_rope": True,
        },
        "encoder": {"hidden_size": 32, "intermediate_size": 64, "num_layers": 1, "num_heads": 2, "head_dim": 16},
        "flow": {"hidden_size": 32, "intermediate_size": 64, "num_layers": 1, "num_heads": 2, "head_dim": 16},
    }
    torch.manual_seed(7)
    m_base = CaramelTorchModel(tiny_cfg)
    base_sd = {k: v.detach().clone() for k, v in m_base.state_dict().items()}

    # Build R4-style model (full_base_lm + acoustic LoRA) and perturb weights
    m_lora = CaramelTorchModel(tiny_cfg)
    m_lora.load_state_dict(base_sd)
    apply_caramel_hybrid_lora(m_lora, r=4, alpha=8.0, full_base_lm=True, trainable_dtype=torch.float32)
    with torch.no_grad():
        for n, p in m_lora.named_parameters():
            if ".lora_B" in n:
                p.normal_(0, 0.05)
    ckpt = extract_trainable_state_dict(m_lora, save_dtype=torch.float32)

    # Build --full-model and warm-start via apply_init_checkpoint (auto-merges LoRAs)
    m_full = CaramelTorchModel(tiny_cfg)
    m_full.load_state_dict(base_sd)
    apply_caramel_hybrid_lora(m_full, full_model=True, trainable_dtype=torch.float32)
    direct, merged = apply_init_checkpoint(m_full, ckpt, lora_r=4, lora_alpha=8.0)
    assert direct > 0 and merged > 0

    m_lora.eval()
    m_full.eval()
    batch = {
        "text_tokens": torch.tensor([[1, 10, 11, 101, 0, 0, 0]], dtype=torch.long),
        "text_mask": torch.tensor([[1, 1, 1, 1, 0, 0, 0]], dtype=torch.float32),
        "audio_mask": torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.float32),
        "loss_mask": torch.tensor([[0, 0, 0, 0, 1, 1, 1]], dtype=torch.float32),
        "stop_labels": torch.tensor([[0, 0, 0, 0, 0, 0, 1]], dtype=torch.long),
        "audio_feats": torch.randn(1, 7, 4, 8),
    }
    torch.manual_seed(123)
    out_lora = m_lora(**batch, cfg_drop_rate=0.0)
    torch.manual_seed(123)
    out_full = m_full(**batch, cfg_drop_rate=0.0)
    assert abs(float(out_lora["loss"]) - float(out_full["loss"])) < 1e-5
    assert abs(float(out_lora["diff_loss"]) - float(out_full["diff_loss"])) < 1e-5
    assert abs(float(out_lora["stop_loss"]) - float(out_full["stop_loss"])) < 1e-5


def test_extended_50_prompt_stress_benchmark() -> None:
    sealed = {json.loads(l)["text"] for l in Path("eval/prompts_fa_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    ext_rows = [json.loads(l) for l in Path("eval/prompts_fa_ext_50.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ext_rows) == 50
    cats = {}
    for r in ext_rows:
        assert r["text"] not in sealed
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    assert cats == {"conversational": 20, "code_switching": 10, "emotional": 10, "long_form": 10}


def test_clean_style_and_pause_splice_hygiene(tmp_path: Path) -> None:
    from train.dataset import can_pause_splice, resolve_clean_style

    # Trust expressive tags on replay, studio Mana, and high-HNR Neyshekar only
    assert resolve_clean_style({"source": "caramel2_replay", "style": "happy", "hnr": 0.60}) == "happy"
    assert resolve_clean_style({"source": "mana", "style": "thinking", "hnr": 0.82}) == "thinking"
    assert resolve_clean_style({"source": "neyshekar", "style": "happy", "hnr": 0.78}) == "happy"
    assert resolve_clean_style({"source": "neyshekar", "style": "happy", "hnr": 0.71}) == "normal"
    assert resolve_clean_style({"source": "cv22_sidon", "style": "happy", "hnr": 0.85}) == "normal"
    assert resolve_clean_style({"source": "yodas2_sidon", "style": "thinking", "hnr": 0.82}) == "normal"
    assert resolve_clean_style({"source": "nava_yt", "style": "serious", "hnr": 0.80}) == "normal"

    # Allow pause splicing only on studio-clean clips (never cv22_sidon or low-HNR)
    assert can_pause_splice({"source": "mana", "hnr": 0.82}) is True
    assert can_pause_splice({"source": "neyshekar", "hnr": 0.78}) is True
    assert can_pause_splice({"source": "neyshekar", "hnr": 0.71}) is False
    assert can_pause_splice({"source": "cv22_sidon", "hnr": 0.88}) is False
    assert can_pause_splice({"source": "yodas2_sidon", "hnr": 0.85}) is False
    assert can_pause_splice({"source": "caramel2_replay", "hnr": 0.55}) is True

    # End-to-end check: cv22_sidon clips keep same-speaker ref conditioning but never pause-splice or emit fake happy style
    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Caramel-2 tokenizer not present")

    cv_hex = "a" * 64
    cv_rows = [
        {"id": f"cv:{i}", "source": "cv22_sidon", "speaker": f"cv22_sidon:{cv_hex}", "recording_id": f"rec_{i}",
         "lang": "fa", "style": "happy", "text": "سلام دنیا", "text_harakat": "", "hnr": 0.82,
         "latents": torch.zeros((8, 4, 64), dtype=torch.float16)}
        for i in range(4)
    ]
    en_rows = [
        {"id": "rep:0", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "style": "happy",
         "text": "Hello!", "text_harakat": "", "hnr": 0.65, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)}
    ]
    torch.save(cv_rows, tmp_path / "shard_cv22_sidon_00000.pt")
    torch.save(en_rows, tmp_path / "shard_replay_00000.pt")

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        min_hnr=0.70,
        schedule_size=20,
        ref_audio_prob=1.0,
        pause_splice_prob=1.0,
    )
    from nimruz_tts.model_torch import PAUSE_TOKENS, REF_AUDIO_START_ID
    pause_ids = set(PAUSE_TOKENS.values())
    for i in range(len(ds)):
        item_idx = ds.index_map[i]
        row = ds.items[item_idx]
        if row["source"] != "cv22_sidon":
            continue
        sample = ds[i]
        toks = sample["text_tokens"].tolist()
        assert REF_AUDIO_START_ID in toks  # CV22 still gets same-speaker reference conditioning
        assert not (pause_ids & set(toks))  # CV22 never gets <p:...> pause spliced
        assert sample["loss_mask"].sum().item() == 8  # Exact single-clip target length (unspliced)


def test_single_gpu_validation_has_explicit_rng_device(monkeypatch):
    from train.train_caramel import setup_distributed

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert setup_distributed()[3] == torch.device("cuda:0")


def test_pilot_schedule_cannot_end_before_training(monkeypatch, tmp_path, capsys):
    import sys
    from train.train_caramel import main

    monkeypatch.setattr(sys, "argv", [
        "train", "--weights-dir", str(tmp_path), "--data-dir", str(tmp_path),
        "--out-dir", str(tmp_path), "--schedule-steps", "500", "--max-steps", "1000",
    ])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "schedule-steps cannot be smaller" in capsys.readouterr().err


def test_extend_completed_pilot_preserves_training_schedule():
    from train.train_caramel import compatible_resume

    meta = dict(run_id="pilot", step=1000, max_steps=1000, schedule_steps=8000)
    assert compatible_resume(meta, "pilot", 1800, 8000)
    assert not compatible_resume(meta, "pilot", 1800, 1800)
    assert not compatible_resume(meta, "other", 1800, 8000)
    assert not compatible_resume(meta, "pilot", 8001, 8000)
    meta["step"] = 500
    assert not compatible_resume(meta, "pilot", 1800, 8000)
    assert compatible_resume(meta, "pilot", 1000, 8000)
    del meta["schedule_steps"]
    assert compatible_resume(meta, "pilot", 1000, 1000)
    assert not compatible_resume(meta, "pilot", 1800, 8000)


def test_r7_structured_textnorm_and_cmudict_g2p() -> None:
    from nimruz_tts.g2p_negara import NegaraG2P, latin_to_negara_phonemes
    from nimruz_tts.textnorm import expand_structured_text

    # Structured text expansion (emails, currencies + /month, units, math)
    assert "اَت" in expand_structured_text("support@example.com") and "دات" in expand_structured_text("support@example.com")
    assert expand_structured_text("$19.99/month") == "نوزده دلار و نود و نه سنت در ماه"
    assert expand_structured_text("$1,250.50") == "هزار و دویست و پنجاه دلار و پنجاه سنت"
    assert expand_structured_text("500 Mbps و 2.5 GB") == "پانصد مگابیت بر ثانیه و دو ممیز پنج گیگابایت"
    assert expand_structured_text("x + y = 10") == "ایکس به علاوه وای مساوی ده"

    # CMUdict + dotted token + contraction English-to-Negara mapping
    assert latin_to_negara_phonemes("config.json") == "kAnfig dAt jeyson"
    assert latin_to_negara_phonemes("nimruz.site") == "nimruz dAt sAyt"
    assert latin_to_negara_phonemes("deadline") == "dedlAyn"
    assert latin_to_negara_phonemes("Friday") == "frAydey"
    assert latin_to_negara_phonemes("learning rate") == "lerning reyt"
    assert latin_to_negara_phonemes("User Experience") == "yuzer ekspiriyens"
    assert latin_to_negara_phonemes("technically") in {"teknikali", "teknikeli"}
    assert latin_to_negara_phonemes("Apache") == "apaCi" or latin_to_negara_phonemes("Apache") == "apACi"
    assert latin_to_negara_phonemes("You're kidding me") == "yur kiding mi"

    # R7 context-sensitive Persian rules
    assert contextual(["دور", "اتاق"], 0, "dure") == "dore"
    assert contextual(["علم", "عزاداری"], 0, "elme") == "alame"
    assert contextual(["سه", "سیر", "سرشیر"], 1, "seyre") == "sire"
    assert contextual(["قورباغه‌ای", "کوچک"], 0, "qurbAqei") == "qurbAqeyi"
    assert contextual(["داداش", "من", "بهت", "گفتم"], 0, "dAdASe") == "dAdAS"
    assert contextual(["پانزدهم", "دی", "هزار"], 1, "di") == "dey"

    # End-to-end check with Nimruz G2P-v3 (if present)
    v3_dir = Path("weights/nimruz-g2p-v3")
    if (v3_dir / "model.safetensors").exists():
        g = NegaraG2P(checkpoint_dir=v3_dir, device="cpu", num_beams=1)
        out_email = g.convert("ایمیل خود را به support@example.com ارسال کنید.", normalize=True, phonemize_latin=True)
        assert "saport at egzampel dAt kAm" in out_email
        out_price = g.convert("هزینه اشتراک Pro برابر با $19.99/month است.", normalize=True, phonemize_latin=True)
        assert "nuzdah dolAr va navad o noh sent dar mAh" in out_price
        out_units = g.convert("سرعت دانلود 500 Mbps و حجم فایل 2.5 GB است.", normalize=True, phonemize_latin=True)
        assert "pAnsad megAbit bar sAniye" in out_units and "gigAbAyt" in out_units
        out_math = g.convert("عبارت x + y = 10 را در نظر بگیرید.", normalize=True, phonemize_latin=True)
        assert "iks be alAve vAy mosAviye dah" in out_math
        out_gpu = g.convert("هزینه‌های پردازش روی GPU بالا بود.", normalize=True, phonemize_latin=True)
        assert "ruye ji pi yu" in out_gpu
        out_boss_tail = g.convert("You're kidding me! تا ۱۴۰۵/۱۰/۱۵ صبر کن.", normalize=True, phonemize_latin=True)
        assert "yur kiding mi!" in out_boss_tail and "pAnzdahome dey" in out_boss_tail


def test_voice_designer_and_api_manifest_autodiscovery(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from nimruz_tts.api.config import APISettings
    from nimruz_tts.voice_designer import (
        VoiceDesignSpec,
        default_flagship_persian_cast,
        load_recording_voice_specs,
        master_studio_reference,
        tag_voice_specs,
    )

    # Synthetic 2s 16 kHz voiced tone
    t = np.linspace(0, 2.0, 32000, endpoint=False, dtype=np.float32)
    sig = (0.05 * np.sin(2.0 * np.pi * 200.0 * t) + 0.02 * np.sin(2.0 * np.pi * 400.0 * t)).astype(np.float32)
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    sf.write(str(rec_dir / "ali-1-male.wav"), sig, 16000)
    sf.write(str(rec_dir / "saba-1-female.wav"), sig, 16000)

    r_specs = load_recording_voice_specs(rec_dir, tag="R")
    assert [s.voice_id for s in r_specs] == ["r_ali", "r_saba"]
    assert all("R" in s.tags for s in r_specs)
    assert r_specs[0].gender == "male" and r_specs[1].gender == "female"

    mastered = master_studio_reference(r_specs[0], target_sr=16000)
    assert mastered.dtype == np.float32 and len(mastered) > 8000
    assert float(np.max(np.abs(mastered))) <= 0.86

    g_specs = tag_voice_specs(default_flagship_persian_cast()[:2], tag="G")
    assert [s.voice_id for s in g_specs] == ["g_darya", "g_setareh"]
    assert all("G" in s.tags and s.display_name.startswith("[G] ") for s in g_specs)

    # APISettings auto-discovers voices.json next to voices.safetensors
    wdir = tmp_path / "weights"
    wdir.mkdir()
    (wdir / "voices.safetensors").write_bytes(b"")
    manifest = wdir / "voices.json"
    manifest.write_text('{"voices": []}', encoding="utf-8")
    cfg = APISettings(weights_dir=wdir)
    assert cfg.resolved_voices_manifest == manifest.resolve()
