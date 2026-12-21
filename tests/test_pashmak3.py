"""Unit & integration tests for Pashmak-3 (Caramel-2-Plus Option 2A) architecture, dataset, and export."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from data.phonemize_manifests import fingerprint
from nimruz_tts.api.backends.base import CaramelTokenizer
from nimruz_tts.lora import (
    LoRALinear,
    apply_caramel_hybrid_lora,
    extract_trainable_state_dict,
    merge_caramel_lora,
)
from nimruz_tts.model_torch import (
    AUDIO_START_ID,
    BOS_ID,
    CaramelTorchModel,
    REF_AUDIO_END_ID,
    REF_AUDIO_START_ID,
)
from nimruz_tts.pashmak3 import (
    HYBRID_EN_END_ID,
    HYBRID_EN_START_ID,
    HYBRID_PHON_END_ID,
    HYBRID_PHON_MASK_ID,
    HYBRID_PHON_START_ID,
    HYBRID_TEXT_END_ID,
    HYBRID_TEXT_START_ID,
    STYLE_VECTOR_DIM,
    build_style_vector,
    compute_studio_cleanliness,
    format_hybrid_text,
)
from train.dataset import CaramelLatentDataset, CaramelTextTokenizer, collate_caramel_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
TOK_PATH = REPO_ROOT / "weights" / "caramel-2" / "tokenizer.json"


def _tiny_cfg() -> dict:
    return {
        "model": "caramel-2",
        "sample_rate": 48000,
        "patch_size": 4,
        "feat_dim": 64,
        "max_length": 256,
        "fsq_dim": 16,
        "fsq_scale": 9,
        "backbone": {
            "vocab_size": 73448,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 16,
            "rms_eps": 1e-5,
            "rope_theta": 10000,
            "max_pos": 1024,
            "rope_orig_max_pos": 1024,
            "rope_short_factor": [1.0] * 8,
            "rope_long_factor": [1.0] * 8,
            "residual_layers": 1,
            "residual_no_rope": True,
        },
        "encoder": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 16,
        },
        "flow": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_layers": 1,
            "num_heads": 2,
            "head_dim": 16,
        },
        "vocoder_rates": [8, 6, 5, 2, 2, 2],
    }


def _dummy_batch(B: int = 2, n_ref: int = 3, n_txt: int = 5, n_tgt: int = 4) -> dict[str, torch.Tensor]:
    T = (n_ref + 2) + n_txt + n_tgt
    tokens = torch.zeros((B, T), dtype=torch.long)
    text_mask = torch.zeros((B, T), dtype=torch.float32)
    audio_mask = torch.zeros((B, T), dtype=torch.float32)
    loss_mask = torch.zeros((B, T), dtype=torch.float32)
    stop_labels = torch.zeros((B, T), dtype=torch.long)
    torch.manual_seed(123)
    audio_feats = torch.randn((B, T, 4, 64), dtype=torch.float32) * 0.25

    cur = 0
    tokens[:, cur] = REF_AUDIO_START_ID
    text_mask[:, cur] = 1.0
    cur += 1
    audio_mask[:, cur : cur + n_ref] = 1.0
    cur += n_ref
    tokens[:, cur] = REF_AUDIO_END_ID
    text_mask[:, cur] = 1.0
    cur += 1

    tokens[:, cur] = BOS_ID
    tokens[:, cur + 1 : cur + n_txt - 1] = torch.randint(1000, 5000, (B, n_txt - 2))
    tokens[:, cur + n_txt - 1] = AUDIO_START_ID
    text_mask[:, cur : cur + n_txt] = 1.0
    cur += n_txt

    audio_mask[:, cur : cur + n_tgt] = 1.0
    loss_mask[:, cur : cur + n_tgt] = 1.0
    stop_labels[:, cur + n_tgt - 1] = 1

    style_vec = torch.tensor(
        [
            build_style_vector("happy", speaking_rate=0.3, energy=0.5, expressiveness=0.4, studio_cleanliness=1.0),
            build_style_vector("serious", speaking_rate=-0.4, energy=-0.2, expressiveness=-0.3, studio_cleanliness=0.6),
        ][:B],
        dtype=torch.float32,
    )
    return {
        "text_tokens": tokens,
        "text_mask": text_mask,
        "audio_feats": audio_feats,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "stop_labels": stop_labels,
        "style_vec": style_vec,
    }


def test_pashmak3_zero_init_step0_exact_parity():
    """Upgrading Caramel-2 -> Pashmak-3 (expanded base/residual + StyleEncoder) must match step-0 loss exactly."""
    torch.manual_seed(7)
    model = CaramelTorchModel(_tiny_cfg()).eval()
    batch = _dummy_batch()

    with torch.no_grad():
        torch.manual_seed(999)
        base_out = model.compute_training_loss(
            batch["text_tokens"],
            batch["text_mask"],
            batch["audio_feats"],
            batch["audio_mask"],
            batch["loss_mask"],
            batch["stop_labels"],
            cfg_drop_rate=0.0,
        )

    info = model.upgrade_to_pashmak3(extra_base_layers=2, extra_res_layers=2, enable_style_encoder=True, style_hidden_dim=32)
    assert info["num_layers"] == 4
    assert info["residual_layers"] == 3
    assert len(model.base_lm.layers) == 4
    assert len(model.residual_lm.layers) == 3
    assert model.style_encoder is not None

    with torch.no_grad():
        torch.manual_seed(999)
        p3_out = model.compute_training_loss(
            batch["text_tokens"],
            batch["text_mask"],
            batch["audio_feats"],
            batch["audio_mask"],
            batch["loss_mask"],
            batch["stop_labels"],
            cfg_drop_rate=0.0,
            style_vec=batch["style_vec"],
            style_cfg_drop_rate=0.0,
        )

    assert abs(float(base_out["loss"]) - float(p3_out["loss"])) < 1e-5
    assert abs(float(base_out["diff_loss"]) - float(p3_out["diff_loss"])) < 1e-5
    assert abs(float(base_out["stop_loss"]) - float(p3_out["stop_loss"])) < 1e-5


def test_pashmak3_mixed_dtype_lora_and_gradient_flow():
    """Verify frozen bf16 + trainable fp32 works cleanly and every new Pashmak-3 parameter wakes up with finite grads."""
    torch.manual_seed(11)
    model = CaramelTorchModel(_tiny_cfg()).to(dtype=torch.bfloat16)
    model.upgrade_to_pashmak3(extra_base_layers=2, extra_res_layers=2, enable_style_encoder=True, style_hidden_dim=32)

    stats = apply_caramel_hybrid_lora(model, r=8, alpha=8.0, dropout=0.0, trainable_dtype=torch.float32)
    assert stats["expanded_base_layers"] == 2
    assert stats["expanded_res_layers"] == 2
    assert stats["has_style_encoder"] == 1

    # Expanded blocks must be directly trainable (NOT LoRA-wrapped), while original blocks ARE LoRA-wrapped
    for idx in model.expanded_base_layers:
        blk = model.base_lm.layers[idx]
        assert not isinstance(blk.self_attn.o_proj, LoRALinear)
        assert blk.self_attn.o_proj.weight.requires_grad
        assert blk.self_attn.o_proj.weight.dtype == torch.float32
    orig_base_idx = [i for i in range(len(model.base_lm.layers)) if i not in model.expanded_base_layers][0]
    assert isinstance(model.base_lm.layers[orig_base_idx].self_attn.q_proj, LoRALinear)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    batch = _dummy_batch()
    model.train()

    # Step 1: every trainable param must get a non-None finite grad (DDP find_unused_parameters=False safe!)
    out1 = model(**batch, cfg_drop_rate=0.0, style_cfg_drop_rate=0.0)
    out1["loss"].backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on step 1 for {name}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite grad on step 1 for {name}"
    assert model.style_encoder is not None
    assert model.style_encoder.to_lm.weight.grad.abs().sum() > 0
    assert model.style_encoder.to_dit.weight.grad.abs().sum() > 0
    for idx in model.expanded_base_layers:
        assert model.base_lm.layers[idx].self_attn.o_proj.weight.grad.abs().sum() > 0
        assert model.base_lm.layers[idx].mlp.down_proj.weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()

    # Step 2: once zero-init projections step away from 0, inner layers (in_proj, q_proj, gate_proj) get non-zero grads
    out2 = model(**batch, cfg_drop_rate=0.0, style_cfg_drop_rate=0.0)
    out2["loss"].backward()
    assert model.style_encoder.in_proj.weight.grad.abs().sum() > 0
    for idx in model.expanded_base_layers:
        assert model.base_lm.layers[idx].self_attn.q_proj.weight.grad.abs().sum() > 0
        assert model.base_lm.layers[idx].mlp.gate_proj.weight.grad.abs().sum() > 0


@pytest.mark.skipif(not TOK_PATH.exists(), reason="Caramel-2 tokenizer not present locally")
def test_option2a_hybrid_text_and_special_tokens():
    """Verify Option 2A <text>+<phon>, <en> protection, <mask> Persian dropout, and single-ID tokenization."""
    raw = "مدل Caramel-2 روی مک‌بوک با GPU عالی کار می‌کند."
    ph = "modele Caramel-2 ruye makbuk bA GPU Ali kAr mikonad."

    formatted = format_hybrid_text(raw, ph, is_english=False, phon_drop_prob=0.0)
    assert formatted.startswith("<text>")
    assert "</text><phon>" in formatted
    assert "<en>Caramel-2</en>" in formatted
    assert "<en>GPU</en>" in formatted

    # With 100% Persian phoneme dropout, Persian words become <mask> while <en> spans & punctuation survive intact!
    dropped = format_hybrid_text(raw, ph, is_english=False, phon_drop_prob=1.0, rng=random.Random(0))
    assert "<mask>" in dropped
    assert "<en>Caramel-2</en>" in dropped
    assert "<en>GPU</en>" in dropped
    assert dropped.endswith(".</phon>")

    # Pure English replay stays unwrapped
    en_only = format_hybrid_text("Hello world, testing Caramel-2.", None, is_english=True, phon_drop_prob=0.5)
    assert en_only == "Hello world, testing Caramel-2."

    for tok_cls in (CaramelTextTokenizer, CaramelTokenizer):
        tok = tok_cls(TOK_PATH)
        ids = tok.encode(dropped)
        assert ids[0] == BOS_ID
        assert HYBRID_TEXT_START_ID in ids
        assert HYBRID_TEXT_END_ID in ids
        assert HYBRID_PHON_START_ID in ids
        assert HYBRID_PHON_END_ID in ids
        assert HYBRID_PHON_MASK_ID in ids
        assert HYBRID_EN_START_ID in ids
        assert HYBRID_EN_END_ID in ids


@pytest.mark.skipif(not TOK_PATH.exists(), reason="Caramel-2 tokenizer not present locally")
def test_pashmak3_continuation_and_style_dataset(tmp_path: Path):
    """Verify rolling continuation masks (loss=0 on ref+prev, loss=1 on curr) and continuous 10D style vectors."""
    items = []
    sidecar_lines = []
    for i in range(4):
        txt = f"سلام شماره {i} روی GPU اجرا می‌شود."
        ph = f"salAm SomAreye {i} ruye GPU ejrA miSavad."
        doc = 10 if i < 2 else 20
        seg = (i % 2) + 1
        cid = f"mana:{doc}-{seg}.wav"
        items.append(
            {
                "id": cid,
                "source": "mana",
                "speaker": "mana_spk0",
                "lang": "fa",
                "style": "happy" if i % 2 == 0 else "normal",
                "hnr": 0.85 if i < 3 else 0.50,
                "text": txt,
                "latents": torch.randn((10 + i, 4, 64), dtype=torch.float16) * 0.3,
            }
        )
        sidecar_lines.append(
            json.dumps({"id": cid, "text_hash": fingerprint(txt), "text_phoneme": ph}, ensure_ascii=False)
        )
    torch.save(items, tmp_path / "shard_0000.pt")
    sidecar_path = tmp_path / "phonemes.jsonl"
    sidecar_path.write_text("\n".join(sidecar_lines) + "\n", encoding="utf-8")

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=TOK_PATH,
        text_mode="hybrid",
        phoneme_map_path=sidecar_path,
        ref_audio_prob=1.0,
        continuation_prob=1.0,
        phoneme_drop_prob=0.25,
        include_style_vec=True,
        seed=42,
    )
    # Item 1 (mana:10-2.wav) has verified predecessor Item 0 (mana:10-1.wav), and ref comes from doc 20!
    pos_item1 = ds.index_map.index(1)
    sample = ds[pos_item1]
    assert "style_vec" in sample
    assert sample["style_vec"].shape == (STYLE_VECTOR_DIM,)
    assert torch.isfinite(sample["style_vec"]).all()

    # Cleanliness ranking check: studio high-HNR > noisy low-HNR
    assert compute_studio_cleanliness(items[0]) > compute_studio_cleanliness(items[3])

    # Sequence invariants: ref prefix + text + prev_patches (loss=0) + curr_patches (loss=1, stop=1 at end)
    tokens = sample["text_tokens"]
    audio_mask = sample["audio_mask"]
    loss_mask = sample["loss_mask"]
    stop_labels = sample["stop_labels"]

    assert (tokens == REF_AUDIO_START_ID).sum() == 1
    assert (tokens == REF_AUDIO_END_ID).sum() == 1
    assert (tokens == AUDIO_START_ID).sum() == 1
    audio_start_pos = int((tokens == AUDIO_START_ID).nonzero(as_tuple=True)[0][0].item())

    # After AUDIO_START_ID, there must be prev_patches (audio_mask=1, loss_mask=0) followed by curr_patches (loss_mask=1)
    post_audio = audio_mask[audio_start_pos + 1 :]
    post_loss = loss_mask[audio_start_pos + 1 :]
    assert post_audio.sum() == len(post_audio)
    assert int((post_loss == 0.0).sum().item()) == items[0]["latents"].shape[0]
    assert int((post_loss == 1.0).sum().item()) == items[1]["latents"].shape[0]
    assert stop_labels.sum() == 1
    assert int(stop_labels[-1].item()) == 1
    assert ds.runtime_stats["cont_with_ref"] >= 1

    batch = collate_caramel_batch([ds[0], ds[pos_item1]])
    assert batch["style_vec"].shape == (2, STYLE_VECTOR_DIM)


def test_pashmak3_export_mlx_roundtrip(tmp_path: Path):
    """Verify exporting a Pashmak-3 Hybrid LoRA checkpoint writes upgraded config.json and reloads strictly."""
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    cfg = _tiny_cfg()
    (base_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(5)
    base_model = CaramelTorchModel(cfg).to(dtype=torch.bfloat16)
    base_model.save_pretrained_weights(base_dir / "model.safetensors")

    # Upgrade to Pashmak-3, apply Hybrid LoRA, perturb new weights, save trainable-only checkpoint
    p3_model = CaramelTorchModel.from_pretrained(base_dir, device="cpu", dtype=torch.bfloat16)
    p3_model.upgrade_to_pashmak3(extra_base_layers=2, extra_res_layers=2, enable_style_encoder=True, style_hidden_dim=256)
    apply_caramel_hybrid_lora(p3_model, r=8, alpha=8.0, dropout=0.0, trainable_dtype=torch.float32)
    with torch.no_grad():
        assert p3_model.style_encoder is not None
        p3_model.style_encoder.to_lm.bias.fill_(0.125)
        p3_model.base_lm.layers[p3_model.expanded_base_layers[0]].self_attn.o_proj.weight.fill_(0.01)

    ckpt_path = tmp_path / "ckpt_step_000500.safetensors"
    save_file(extract_trainable_state_dict(p3_model, save_dtype=torch.bfloat16), str(ckpt_path))

    # Run train.export_mlx subprocess
    out_dir = tmp_path / "exported"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "train.export_mlx",
            "--weights-dir",
            str(base_dir),
            "--checkpoints",
            f"{ckpt_path}:1.0",
            "--out-dir",
            str(out_dir),
            "--lora-r",
            "8",
            "--lora-alpha",
            "8.0",
        ],
        check=True,
        cwd=str(REPO_ROOT),
    )

    reloaded = CaramelTorchModel.from_pretrained(out_dir, device="cpu", dtype=torch.bfloat16)
    assert len(reloaded.base_lm.layers) == 4
    assert len(reloaded.residual_lm.layers) == 3
    assert reloaded.style_encoder is not None
    assert torch.allclose(
        reloaded.style_encoder.to_lm.bias.float(),
        torch.full_like(reloaded.style_encoder.to_lm.bias.float(), 0.125),
        atol=1e-2,
    )
    # Compare against in-memory merged reference
    merge_caramel_lora(p3_model)
    assert torch.allclose(
        reloaded.base_lm.layers[p3_model.expanded_base_layers[0]].self_attn.o_proj.weight.float(),
        p3_model.base_lm.layers[p3_model.expanded_base_layers[0]].self_attn.o_proj.weight.float(),
        atol=1e-2,
    )
    # Layer depth changed (2/1 -> 4/3), so stale voices.safetensors must NOT be copied
    assert not (out_dir / "voices.safetensors").exists()


G2P_V3_DIR = REPO_ROOT / "weights" / "nimruz-g2p-v3"


@pytest.mark.skipif(not G2P_V3_DIR.exists(), reason="Nimruz G2P-v3 weights not present locally")
def test_source_tagged_english_no_persian_homograph_collision():
    """F2 regression: source-segment tag_latin=True must never tag Persian 'من' (man) or 'بد' (bad) as <en>."""
    from data.phonemize_manifests import check_label
    from nimruz_tts.api.frontend import TextFrontend
    from nimruz_tts.g2p_negara import NegaraG2P

    g2p = NegaraG2P(checkpoint_dir=G2P_V3_DIR, device="cpu", num_beams=1)
    cases = [
        "من معنی man رو می‌دونم.",
        "هوای بد رو به انگلیسی bad می‌گن.",
        "مدل RTX 3090 رو خریدم.",
        "Budgetمون رو نصف کردیم.",
    ]
    out = g2p.convert_batch(cases, normalize=True, phonemize_latin=False, tag_latin=True)
    assert out[0].startswith("man ") and out[0].count("<en>") == 1 and "<en>man</en>" in out[0]
    assert "havAye bad " in out[1] and out[1].count("<en>") == 1 and "<en>bad</en>" in out[1]
    assert "<en>RTX 3090</en>" in out[2]
    assert "<en>Budget</en>" in out[3]
    for raw, ph in zip(cases, out):
        assert check_label(raw, ph, phonemize_latin=False)

    # Verify API TextFrontend 'tagged' mode matches and rejects missing G2P explicitly
    fe_missing = TextFrontend(g2p_dir=None, default_text_mode="tagged")
    with pytest.raises(RuntimeError, match="requires Negara/Nimruz G2P"):
        fe_missing.prepare("سلام GPU")
    fe_ok = TextFrontend(g2p_dir=G2P_V3_DIR, default_text_mode="tagged")
    assert fe_ok.prepare(cases[0]) == out[0]


def test_verified_adjacent_continuation_rules():
    """Verify strict same-recording adjacency across flat, nested provenance, 0.0 timestamps & missing metadata."""
    from train.dataset import build_verified_adjacent_prev, recording_group_id

    items = [
        # Mana doc 5: 1 -> 2 (valid), 2 -> 4 (skipped seg, invalid)
        {"id": "mana:5-1.wav", "source": "mana", "lang": "fa", "n_patches": 20},
        {"id": "mana:5-2.wav", "source": "mana", "lang": "fa", "n_patches": 25},
        {"id": "mana:5-4.wav", "source": "mana", "lang": "fa", "n_patches": 20},
        # YODAS2 flat metadata: 0 -> 1 gap 0.5s (valid, start_sec=0.0 preserved), 1 -> 2 gap 4.0s (invalid)
        {"id": "yodas2_sidon:fa:0:0", "source": "yodas2_sidon", "recording_id": "vidX", "lang": "fa", "start_sec": 0.0, "end_sec": 3.0, "n_patches": 18},
        {"id": "yodas2_sidon:fa:0:1", "source": "yodas2_sidon", "recording_id": "vidX", "lang": "fa", "start_sec": 3.5, "end_sec": 7.0, "n_patches": 22},
        {"id": "yodas2_sidon:fa:0:2", "source": "yodas2_sidon", "recording_id": "vidX", "lang": "fa", "start_sec": 11.0, "end_sec": 14.0, "n_patches": 19},
        # YODAS2 nested `provenance` shard layout (actual extract_latents.py format!), incl. 0.0 timestamp
        {"id": "yodas2_sidon:fa:1:0", "source": "yodas2_sidon", "lang": "fa", "n_patches": 19, "provenance": {"recording_id": "vidNested", "start_sec": 0.0, "end_sec": 3.0}},
        {"id": "yodas2_sidon:fa:1:1", "source": "yodas2_sidon", "lang": "fa", "n_patches": 19, "provenance": {"recording_id": "vidNested", "start_sec": 3.5, "end_sec": 6.5}},
        # YODAS2 missing metadata (must NOT crash or pair)
        {"id": "yodas2_sidon:fa:2:0", "source": "yodas2_sidon", "lang": "fa", "n_patches": 15, "provenance": {}},
        {"id": "yodas2_sidon:fa:2:1", "source": "yodas2_sidon", "lang": "fa", "n_patches": 15},
        # Nava YT vid abcd: gap 1.0s (valid), gap 5.0s (invalid)
        {"id": "nava_yt:abcdef01-16000-48000", "source": "nava_yt", "lang": "fa", "n_patches": 15},
        {"id": "nava_yt:abcdef01-64000-112000", "source": "nava_yt", "lang": "fa", "n_patches": 20},
        {"id": "nava_yt:abcdef01-192000-240000", "source": "nava_yt", "lang": "fa", "n_patches": 20},
        # Neyshekar shuffled: NEVER paired even with same speaker & consecutive IDs
        {"id": "neyshekar:10", "source": "neyshekar", "speaker": "neyshekar:99", "lang": "fa", "n_patches": 20},
        {"id": "neyshekar:11", "source": "neyshekar", "speaker": "neyshekar:99", "lang": "fa", "n_patches": 20},
    ]
    adj, counts = build_verified_adjacent_prev(items, max_gap_sec=2.5, max_prev_patches=64, max_pair_patches=170)
    assert adj == {1: 0, 4: 3, 7: 6, 11: 10}
    assert counts == {"mana": 1, "yodas2_sidon": 2, "nava_yt": 1}
    assert recording_group_id(items[0]) == "mana:5"
    assert recording_group_id(items[6]) == "vidNested"
    assert recording_group_id(items[8]) == ""
    assert recording_group_id(items[10]) == "nava_yt:abcdef01"


@pytest.mark.skipif(not G2P_V3_DIR.exists(), reason="Nimruz G2P-v3 weights not present locally")
def test_pre_latin_va_and_tech_lexicon_polish():
    """Verify 'و Budgetمون' -> 'va bajet mun', 'CPU و RAM' -> 'si pi yu va ram', 'Apache' -> 'ApACi'."""
    from nimruz_tts.g2p_negara import NegaraG2P, latin_to_negara_phonemes

    assert latin_to_negara_phonemes("Apache") == "apACi"
    assert latin_to_negara_phonemes("streaming latency") == "estriming leytensi"
    g2p = NegaraG2P(checkpoint_dir=G2P_V3_DIR, device="cpu", num_beams=1)
    out = g2p.convert_batch(
        [
            "و Budgetمون رو نصف کردیم.",
            "با CPU و RAM سازگار است و زیر مجوز Apache 2.0 منتشر شده.",
        ],
        normalize=True,
        phonemize_latin=True,
    )
    assert "va bajet" in out[0]
    assert "si pi yu va ram" in out[1]
    assert "apACi" in out[1]


def test_full_model_freeze_feat_encoder_mixed_dtype_step():
    """Verify --full-model --freeze-feat-encoder keeps feat_encoder frozen in BF16 while updating base_lm + residual_lm + LocDiT."""
    torch.manual_seed(19)
    model = CaramelTorchModel(_tiny_cfg()).to(dtype=torch.bfloat16)
    stats = apply_caramel_hybrid_lora(
        model,
        trainable_dtype=torch.float32,
        full_model=True,
        freeze_feat_encoder=True,
    )
    assert stats["full_model"] == 1
    assert stats["freeze_feat_encoder"] == 1
    assert 0 < stats["trainable_params"] < stats["total_params"]

    for p in model.feat_encoder.parameters():
        assert not p.requires_grad
        assert p.dtype == torch.bfloat16
    for mod in (model.base_lm, model.residual_lm, model.feat_decoder.estimator):
        assert all(p.requires_grad and p.dtype == torch.float32 for p in mod.parameters())

    batch = _dummy_batch()
    model.train()
    out = model(
        batch["text_tokens"],
        batch["text_mask"],
        batch["audio_feats"],
        batch["audio_mask"],
        batch["loss_mask"],
        batch["stop_labels"],
        cfg_drop_rate=0.0,
    )
    out["loss"].backward()
    assert all(p.grad is None for p in model.feat_encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.base_lm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.residual_lm.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.feat_decoder.estimator.parameters())


def test_count_audio_patches_and_bounded_continuation_cap():
    """Verify exact patch counting across (1, T, 64), (T, 64), (1, P, 4, 64) and <=64-patch cap in TTSService."""
    import numpy as np
    from nimruz_tts.api.service import MAX_CONT_PREV_PATCHES, _count_audio_patches

    assert MAX_CONT_PREV_PATCHES == 64
    assert _count_audio_patches(None) == 0
    assert _count_audio_patches(np.zeros((1, 256, 64), dtype=np.float32)) == 64
    assert _count_audio_patches(np.zeros((1, 260, 64), dtype=np.float32)) == 65
    assert _count_audio_patches(np.zeros((160, 64), dtype=np.float32)) == 40
    assert _count_audio_patches(np.zeros((1, 48, 4, 64), dtype=np.float32)) == 48


def test_continuation_sources_history_only_filter_and_counters(tmp_path):
    """Verify --continuation-sources restricts ONLY prev history pairs while preserving all target/ref/replay items."""
    import json
    from train.dataset import CaramelLatentDataset, build_verified_adjacent_prev

    items = [
        {"id": "mana:5-1.wav", "source": "mana", "speaker": "mana:spk0", "lang": "fa", "text": "سلام یک", "hnr": 0.85, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "mana:5-2.wav", "source": "mana", "speaker": "mana:spk0", "lang": "fa", "text": "سلام دو", "hnr": 0.85, "latents": torch.zeros((14, 4, 64), dtype=torch.float16)},
        {"id": "mana:9-1.wav", "source": "mana", "speaker": "mana:spk0", "lang": "fa", "text": "سلام سه", "hnr": 0.85, "latents": torch.zeros((10, 4, 64), dtype=torch.float16)},
        {"id": "yodas2_sidon:fa:1:0", "source": "yodas2_sidon", "lang": "fa", "text": "یوداس یک", "hnr": 0.80, "latents": torch.zeros((12, 4, 64), dtype=torch.float16), "provenance": {"recording_id": "v1", "start_sec": 0.0, "end_sec": 2.0}},
        {"id": "yodas2_sidon:fa:1:1", "source": "yodas2_sidon", "lang": "fa", "text": "یوداس دو", "hnr": 0.80, "latents": torch.zeros((12, 4, 64), dtype=torch.float16), "provenance": {"recording_id": "v1", "start_sec": 2.5, "end_sec": 4.5}},
        {"id": "nava_yt:abcdef01-16000-48000", "source": "nava_yt", "lang": "fa", "text": "نوا یک", "hnr": 0.80, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "nava_yt:abcdef01-64000-96000", "source": "nava_yt", "lang": "fa", "text": "نوا دو", "hnr": 0.80, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "replay_00000", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "text": "Hello world.", "hnr": 0.80, "latents": torch.zeros((10, 4, 64), dtype=torch.float16)},
    ]

    adj_all, cnt_all = build_verified_adjacent_prev(items)
    assert cnt_all == {"mana": 1, "yodas2_sidon": 1, "nava_yt": 1}
    adj_mana, cnt_mana = build_verified_adjacent_prev(items, allowed_sources=["mana"])
    assert adj_mana == {1: 0}
    assert cnt_mana == {"mana": 1}

    torch.save(items, tmp_path / "shard_00000.pt")
    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        return
    ds_all = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        schedule_size=16,
        schedule_seed=42,
        continuation_prob=1.0,
        ref_audio_prob=1.0,
        pause_splice_prob=0.0,
    )
    ds_mana = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        coverage=True,
        schedule_size=16,
        schedule_seed=42,
        continuation_prob=1.0,
        continuation_sources=["mana"],
        ref_audio_prob=1.0,
        pause_splice_prob=0.0,
    )
    # Targets, schedule, and speaker pools must be 100% identical
    assert len(ds_mana.items) == len(ds_all.items) == len(items)
    assert ds_mana.index_map == ds_all.index_map
    assert ds_mana.adjacent_counts_by_source == {"mana": 1}
    assert ds_all.adjacent_counts_by_source == {"mana": 1, "yodas2_sidon": 1, "nava_yt": 1}

    for i in range(len(ds_mana)):
        _ = ds_mana[i]
    st = ds_mana.runtime_stats
    assert st["total_items"] == 16
    assert st["cont_src_mana"] > 0
    assert st["cont_src_yodas2_sidon"] == 0
    assert st["cont_src_nava_yt"] == 0
    assert st["cont_src_other"] == 0
    assert st["cont_with_ref"] + st["cont_no_ref"] == st["cont_src_mana"]


def test_auditable_allowlist_and_frozen_val_isolation(tmp_path):
    """Verify --allowlist requires --frozen-val, excludes val overlaps, and keeps admitted rows strictly target-only."""
    import json
    from data.phonemize_manifests import fingerprint
    from train.dataset import CaramelLatentDataset, can_pause_splice, resolve_clean_style, speaker_key

    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Caramel-2 tokenizer not present locally")

    val_text = "این یک جمله آزمایشی برای اعتبارسنجی است."
    rec_text = "صدای مردانه استودیویی که قبلا به اشتباه حذف شده بود."
    items = [
        {"id": "mana:1-1.wav", "source": "mana", "speaker": "mana:spk0", "lang": "fa", "text": val_text, "hnr": 0.85, "dur": 4.0, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "mana:2-1.wav", "source": "mana", "speaker": "mana:spk0", "lang": "fa", "text": "سلام صبح بخیر", "hnr": 0.85, "dur": 3.0, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "neyshekar:100", "source": "neyshekar", "speaker": "neyshekar:42", "lang": "fa", "text": rec_text, "hnr": 0.62, "dur": 5.0, "style": "happy", "latents": torch.zeros((14, 4, 64), dtype=torch.float16)},
        {"id": "neyshekar:101", "source": "neyshekar", "speaker": "neyshekar:42", "lang": "fa", "text": val_text, "hnr": 0.60, "dur": 4.0, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "neyshekar:102", "source": "neyshekar", "speaker": "neyshekar:42", "lang": "fa", "text": "ردیف تایید نشده", "hnr": 0.60, "dur": 3.0, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "neyshekar:103", "source": "neyshekar", "speaker": "neyshekar:42", "lang": "fa", "text": "کنترل عادی", "hnr": 0.60, "dur": 3.0, "latents": torch.zeros((12, 4, 64), dtype=torch.float16)},
        {"id": "replay_00000", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "text": "Hello world.", "hnr": 0.80, "dur": 2.0, "latents": torch.zeros((10, 4, 64), dtype=torch.float16)},
    ]
    torch.save(items, tmp_path / "shard_00000.pt")

    frozen_p = tmp_path / "validation_frozen.jsonl"
    frozen_p.write_text(json.dumps({"id": "mana:1-1.wav", "text_hash": fingerprint(val_text)}) + "\n", encoding="utf-8")

    allow_p = tmp_path / "allowlist.jsonl"
    allow_rows = [
        {"id": "neyshekar:100", "text_hash": fingerprint(rec_text), "approved": True, "control": False},
        {"id": "neyshekar:101", "text_hash": fingerprint(val_text), "approved": True, "control": False},   # overlaps val text -> must block!
        {"id": "neyshekar:102", "text_hash": fingerprint("ردیف تایید نشده"), "approved": False, "control": False},  # unapproved -> must ignore!
        {"id": "neyshekar:103", "text_hash": fingerprint("کنترل عادی"), "approved": True, "control": True},  # control -> must ignore!
    ]
    allow_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in allow_rows) + "\n", encoding="utf-8")

    # Allowlist without frozen-val MUST fail
    with pytest.raises(ValueError, match="requires --frozen-val"):
        CaramelLatentDataset(data_dir=tmp_path, tokenizer_path=tok_path, min_hnr=0.70, allowlist_path=allow_p)

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        min_hnr=0.70,
        allowlist_path=allow_p,
        frozen_val_path=frozen_p,
        coverage=True,
        schedule_size=8,
        schedule_seed=42,
    )
    assert len(ds.validation_samples) == 1
    ids = {r["id"] for r in ds.items}
    assert "neyshekar:100" in ids
    assert "mana:1-1.wav" not in ids
    assert "neyshekar:101" not in ids
    assert "neyshekar:102" not in ids
    assert "neyshekar:103" not in ids
    assert ds.allowlist_stats["admitted_clips"] == 1
    assert ds.allowlist_stats["val_overlap_blocked"] == 1
    assert ds.allowlist_stats["unapproved_ignored"] == 1
    assert ds.allowlist_stats["controls_ignored"] == 1

    rec = next(r for r in ds.items if r["id"] == "neyshekar:100")
    assert speaker_key(rec) is None
    assert resolve_clean_style(rec) == "normal"
    assert can_pause_splice(rec) is False
    assert ("neyshekar", "neyshekar:42") not in ds.by_speaker


def test_post_cap_max_speaker_share_exact_and_rotating():
    """Verify max_speaker_share enforces exact post-cap share AND rotates through all dominant-speaker clips."""
    from train.dataset import coverage_schedule

    items = []
    # 60 Mana clips (dominant single narrator), 70 non-Mana clips across 35 speakers, 10 EN replay
    for i in range(60):
        items.append({"id": f"mana:1-{i}.wav", "source": "mana", "speaker": "mana:mana_spk0"})
    for i in range(70):
        items.append({"id": f"neyshekar:{i}", "source": "neyshekar", "speaker": f"neyshekar:{i % 35}"})
    for i in range(10):
        items.append({"id": f"replay:{i}", "source": "caramel2_replay", "speaker": "caramel-2-female"})

    # Request max_speaker_share=0.30 -> cap = floor(0.30 * 70 / 0.70) = 30 per pass -> exact 30 / 100 = 30.0%!
    # Over 2 full Persian passes (200 Persian draws = 211 total w/ 5% replay), all 60 Mana clips must appear!
    sched = coverage_schedule(items, total=211, seed=42, max_speaker_share=0.30)
    fa_idxs = [i for i in sched if items[i]["source"] != "caramel2_replay"]
    mana_idxs = [i for i in fa_idxs if items[i]["source"] == "mana"]
    assert len(fa_idxs) == 200
    assert len(mana_idxs) == 60  # exact 30.0% of 200 Persian draws
    assert len(set(mana_idxs)) == 60  # rotated through ALL 60 unique Mana clips across the 2 passes!

    # Deterministic repeatability check
    assert sched == coverage_schedule(items, total=211, seed=42, max_speaker_share=0.30)

    # Edge case: impossible cap (only 2 speakers, requesting 0.30) must equalize without dividing by zero
    two_spk = (
        [{"id": f"m:{i}", "source": "mana", "speaker": "mana:mana_spk0"} for i in range(10)]
        + [{"id": f"n:{i}", "source": "neyshekar", "speaker": "neyshekar:1"} for i in range(4)]
        + [{"id": "e:0", "source": "caramel2_replay", "speaker": "caramel-2-female"}]
    )
    sched2 = coverage_schedule(two_spk, total=100, seed=7, max_speaker_share=0.30)
    fa2 = [i for i in sched2 if two_spk[i]["source"] != "caramel2_replay"]
    m2 = sum(1 for i in fa2 if two_spk[i]["source"] == "mana")
    assert abs(m2 / len(fa2) - 0.5) < 0.08


def test_frozen_val_preserved_when_source_excluded(tmp_path: Path):
    """Codex regression: --exclude-sources nava_yt + --frozen-val must keep all frozen val clips without training on excluded sources."""
    from data.phonemize_manifests import fingerprint
    from train.dataset import CaramelLatentDataset

    tok_path = REPO_ROOT / "weights" / "caramel-2" / "tokenizer.json"
    if not tok_path.exists():
        pytest.skip("caramel-2 tokenizer not present locally")

    nava_val_txt = "این جمله ولیدیشن از نوا است"
    mana_tr_txt = "متن تمرینی استودیویی مانا"
    items = [
        {"id": "nava_yt:val1", "source": "nava_yt", "speaker": "nava_yt:vid1", "lang": "fa", "style": "normal", "text": nava_val_txt, "dur": 2.0, "hnr": 0.78, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
        {"id": "nava_yt:tr1", "source": "nava_yt", "speaker": "nava_yt:vid2", "lang": "fa", "style": "normal", "text": "متن وب حذف‌شده", "dur": 2.0, "hnr": 0.78, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
        {"id": "mana:1-1.wav", "source": "mana", "speaker": "mana:mana_spk0", "lang": "fa", "style": "normal", "text": mana_tr_txt, "dur": 2.0, "hnr": 0.85, "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
        {"id": "replay:0", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "style": "normal", "text": "Hello", "dur": 1.0, "hnr": 0.85, "latents": torch.zeros((6, 4, 64), dtype=torch.float16)},
    ]
    torch.save(items, tmp_path / "shard_00000.pt")
    frozen_p = tmp_path / "validation_frozen.jsonl"
    frozen_p.write_text(json.dumps({"id": "nava_yt:val1", "text_hash": fingerprint(nava_val_txt)}) + "\n", encoding="utf-8")

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        min_hnr=0.70,
        exclude_sources=["nava_yt"],
        frozen_val_path=frozen_p,
        coverage=True,
        schedule_size=10,
        schedule_seed=42,
    )
    assert len(ds.validation_samples) == 1
    assert all(r["source"] != "nava_yt" for r in ds.items)
    assert {r["id"] for r in ds.items} == {"mana:1-1.wav", "replay:0"}


def test_4090_launcher_pins_rev_and_exact_polish_ckpt_path(tmp_path: Path):
    """Codex regression: 4090 launcher pins DATA_REV, survives fresh empty WORK_DIR under pipefail, and checks exact polish ckpt path."""
    import os

    script_path = REPO_ROOT / "scripts" / "train_pashmak3_4090.sh"
    script = script_path.read_text(encoding="utf-8")
    assert "e361559978625c5b7ea37b24f587876ba8a57414" in script
    assert "--revision \"$DATA_REV\"" in script
    assert "out/$HUB_PREFIX/checkpoints" not in script
    assert 'MAIN_CKPT="$WORK_DIR/out/$HUB_PREFIX/${FINAL_TAG}.safetensors"' in script
    assert 'ls -1 "$LATENTS_DIR"/shard_*.pt' not in script

    # Dry-run launcher in a fresh empty WORK_DIR with stubbed nvidia-smi, hf, and python
    bin_dir = tmp_path / "stub_bin"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text("#!/usr/bin/env bash\necho 'RTX 4090, 24564 MiB'\n", encoding="utf-8")
    (bin_dir / "hf").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "dest=''\n"
        "for ((i=1; i<=$#; i++)); do\n"
        "  if [ \"${!i}\" = '--local-dir' ]; then j=$((i+1)); dest=\"${!j}\"; fi\n"
        "done\n"
        "mkdir -p \"$dest\"\n"
        "if [[ \"$*\" == *'nimruz-caramel2-latents'* ]]; then\n"
        "  for k in $(seq 0 307); do : > \"$dest/shard_stub_$(printf '%05d' $k).pt\"; done\n"
        "  : > \"$dest/phonemes_pashmak3_g2pv3_v2.jsonl\"\n"
        "  : > \"$dest/allowlist_neyshekar_v1.jsonl\"\n"
        "  : > \"$dest/validation_frozen.jsonl\"\n"
        "fi\n",
        encoding="utf-8",
    )
    (bin_dir / "python").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "if [[ \"$*\" == *'train.export_mlx'* ]]; then\n"
        "  for ((i=1; i<=$#; i++)); do\n"
        "    if [ \"${!i}\" = '--out-dir' ]; then j=$((i+1)); mkdir -p \"${!j}\"; : > \"${!j}/model.safetensors\"; fi\n"
        "  done\n"
        "  exit 0\n"
        "fi\n"
        "if [[ \"$*\" == *'train.train_caramel'* ]]; then\n"
        "  echo \"STUB_TRAINER_OK: $*\"\n"
        "  exit 0\n"
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    for name in ("nvidia-smi", "hf", "python"):
        (bin_dir / name).chmod(0o755)

    work_dir = tmp_path / "fresh_work"
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["HF_TOKEN"] = "hf_stub_token"
    env["MODE"] = "main"
    env["POLISH_STEPS"] = "0"
    env["SKIP_PIP"] = "1"
    env["WORK_DIR"] = str(work_dir)
    proc = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Launcher failed in fresh WORK_DIR:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "STUB_TRAINER_OK:" in proc.stdout
    assert "latents_e3615599/phonemes_pashmak3_g2pv3_v2.jsonl" in proc.stdout
    assert "allowlist_neyshekar_v1.jsonl" in proc.stdout
    assert "validation_frozen.jsonl" in proc.stdout
