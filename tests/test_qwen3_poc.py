"""Unit tests for the Qwen3-TTS Raw-Persian POC pipeline (zero GPU / zero downloads needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from qwen3_poc.prepare_data import assign_distinct_ref, select_speaker_refs
from qwen3_poc.prosody_filter import (
    apply_deepseek_punctuation,
    is_prosody_stable,
    measure_prosody_stability,
)
from qwen3_poc.train_qwen3_fa import (
    compute_talker_step,
    find_free_language_id,
    inject_language_id_into_batch,
    warm_start_persian_language_id,
)


def test_prosody_stability_accepts_calm_rejects_shouting_spike():
    sr = 24000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Calm voiced tone at 160 Hz with steady amplitude
    calm = 0.25 * np.sin(2 * np.pi * 160.0 * t).astype(np.float32)
    s_calm = measure_prosody_stability(calm, sr=sr)
    ok_calm, reason_calm = is_prosody_stable(s_calm)
    assert ok_calm, f"Calm speech unexpectedly rejected: {reason_calm} ({s_calm})"

    # Sudden loud shouting spike (+16 dB burst in the middle)
    spiky = calm.copy() * 0.25
    spiky[int(sr * 0.8) : int(sr * 1.15)] *= 8.0
    s_spiky = measure_prosody_stability(spiky, sr=sr)
    ok_spiky, reason_spiky = is_prosody_stable(s_spiky, max_rms_range_db=13.5)
    assert not ok_spiky and reason_spiky == "rms_spike", f"Expected rms_spike drop, got {ok_spiky}/{reason_spiky} ({s_spiky})"


def test_apply_deepseek_punctuation_raw_persian():
    raw = "راستش یه چیزی فهمیدم که خیلی مهمه مگه نه"
    marks = {"3": "،", "6": "؟"}
    out = apply_deepseek_punctuation(raw, marks)
    assert out == "راستش یه چیزی فهمیدم، که خیلی مهمه؟ مگه نه."
    assert "<p:" not in out


def test_distinct_speaker_ref_pairing():
    items = [
        {"id": "c1", "speaker_id": "s1", "dur": 5.2, "rms_range_db": 4.0, "f0_ratio": 1.1, "audio": "a1.wav", "text": "t1"},
        {"id": "c2", "speaker_id": "s1", "dur": 6.0, "rms_range_db": 5.0, "f0_ratio": 1.2, "audio": "a2.wav", "text": "t2"},
        {"id": "c3", "speaker_id": "s1", "dur": 5.5, "rms_range_db": 6.0, "f0_ratio": 1.15, "audio": "a3.wav", "text": "t3"},
    ]
    refs = select_speaker_refs(items)
    for i, it in enumerate(items):
        r = assign_distinct_ref(it, refs["s1"], i)
        assert r is not None and r["id"] != it["id"]


def test_persian_language_id_warm_start_and_prefix_injection():
    tcfg = SimpleNamespace(
        vocab_size=3072,
        codec_language_id={"chinese": 2055, "english": 2050, "japanese": 2058},
        codec_pad_id=2148,
        codec_bos_id=2149,
        codec_eos_token_id=2150,
        codec_think_id=2154,
        codec_nothink_id=2155,
        codec_think_bos_id=2156,
        codec_think_eos_id=2157,
        tts_pad_token_id=151671,
    )
    pid, existing = find_free_language_id(tcfg)
    assert pid == 2059
    assert set(existing) == {2050, 2055, 2058}

    # Verify mean warm-start math
    emb = nn.Embedding(3072, 8)
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[2050].fill_(1.0)
        emb.weight[2055].fill_(2.0)
        emb.weight[2058].fill_(3.0)
    mock_cfg = SimpleNamespace(talker_config=tcfg, tts_pad_token_id=151671)
    mock_model = SimpleNamespace(
        config=mock_cfg,
        talker=SimpleNamespace(model=SimpleNamespace(codec_embedding=emb)),
    )
    reg_id = warm_start_persian_language_id(mock_model, mock_cfg)
    assert reg_id == 2059
    assert mock_cfg.talker_config.codec_language_id["persian"] == 2059
    assert torch.allclose(emb.weight[2059], torch.full((8,), 2.0))

    # Verify prefix injection shifts [nothink, think_bos, think_eos] -> [think, think_bos, 2059, think_eos]
    B, T = 2, 12
    input_ids = torch.zeros((B, T, 2), dtype=torch.long)
    input_ids[:, 3, 1] = 2155  # nothink
    input_ids[:, 4, 1] = 2156  # think_bos
    input_ids[:, 5, 1] = 2157  # think_eos
    input_ids[:, 7, 1] = 2149  # bos
    batch = {
        "input_ids": input_ids,
        "codec_ids": torch.zeros((B, T, 16), dtype=torch.long),
        "codec_0_labels": torch.full((B, T), -100, dtype=torch.long),
        "attention_mask": torch.ones((B, T), dtype=torch.long),
        "text_embedding_mask": torch.ones((B, T, 1), dtype=torch.long),
        "codec_embedding_mask": torch.ones((B, T, 1), dtype=torch.long),
        "codec_mask": torch.zeros((B, T), dtype=torch.bool),
    }
    batch["codec_embedding_mask"][:, :3, 0] = 0
    batch["codec_embedding_mask"][:, 6, 0] = 0  # speaker slot
    out = inject_language_id_into_batch(batch, mock_cfg, reg_id)
    assert out["input_ids"].shape == (B, T + 1, 2)
    assert out["input_ids"][0, 3:7, 1].tolist() == [2154, 2156, 2059, 2157]
    assert out["input_ids"][0, 5, 0].item() == 151671  # tts_pad_token_id in text channel
    assert out["text_embedding_mask"][0, 5, 0].item() == 1
    assert out["codec_embedding_mask"][0, 7, 0].item() == 0  # speaker slot shifted cleanly by +1
    assert out["codec_0_labels"][0, 5].item() == -100


class _TinyTalkerBackbone(nn.Module):
    def __init__(self, hidden: int = 16, text_vocab: int = 64, codec_vocab: int = 32):
        super().__init__()
        self.text_embedding = nn.Embedding(text_vocab, hidden)
        self.codec_embedding = nn.Embedding(codec_vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)

    def forward(self, inputs_embeds, attention_mask=None, use_cache=False, return_dict=True):
        return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))


class _TinyCodePredictor(nn.Module):
    def __init__(self, hidden: int = 16, codec_vocab: int = 32):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(codec_vocab, hidden) for _ in range(15)])

    def get_input_embeddings(self):
        return self.embs


class _TinyQwen3TTS(nn.Module):
    def __init__(self, hidden: int = 16, codec_vocab: int = 32):
        super().__init__()
        self.speaker_encoder = nn.Linear(8, hidden)
        self.talker = nn.Module()
        self.talker.model = _TinyTalkerBackbone(hidden=hidden, codec_vocab=codec_vocab)
        self.talker.text_projection = nn.Linear(hidden, hidden)
        self.talker.codec_head = nn.Linear(hidden, codec_vocab)
        self.talker.code_predictor = _TinyCodePredictor(hidden=hidden, codec_vocab=codec_vocab)


def test_compute_talker_step_single_shift_and_frozen_code_predictor():
    model = _TinyQwen3TTS()
    for p in model.parameters():
        p.requires_grad = False
    for p in model.talker.model.parameters():
        p.requires_grad = True
    for p in model.talker.codec_head.parameters():
        p.requires_grad = True
    for p in model.talker.text_projection.parameters():
        p.requires_grad = True

    B, T = 2, 10
    codec_0_labels = torch.full((B, T), -100, dtype=torch.long)
    codec_0_labels[:, 6:] = torch.randint(0, 32, (B, 4))
    text_mask = torch.zeros((B, T, 1), dtype=torch.long)
    text_mask[:, :4, 0] = 1
    codec_mask_emb = torch.ones((B, T, 1), dtype=torch.long)
    codec_mask_emb[:, 5, 0] = 0  # speaker slot
    codec_mask = torch.zeros((B, T), dtype=torch.bool)
    codec_mask[:, 6:] = True

    batch = {
        "input_ids": torch.randint(0, 32, (B, T, 2)),
        "codec_ids": torch.randint(0, 32, (B, T, 16)),
        "ref_mels": torch.randn((B, 8)),
        "text_embedding_mask": text_mask,
        "codec_embedding_mask": codec_mask_emb,
        "attention_mask": torch.ones((B, T), dtype=torch.long),
        "codec_0_labels": codec_0_labels,
        "codec_mask": codec_mask,
    }
    loss, t_loss, s_loss = compute_talker_step(model, batch, torch.device("cpu"), train_sub_talker=False)
    assert torch.isfinite(loss) and t_loss > 0.0 and s_loss == 0.0
    loss.backward()
    assert model.talker.codec_head.weight.grad is not None
    assert model.talker.code_predictor.embs[0].weight.grad is None
    assert model.speaker_encoder.weight.grad is None
