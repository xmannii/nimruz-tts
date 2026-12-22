"""Unit tests for Nimruz G2P-v4 deterministic parser, structured normalizer, and shared-encoder Ezafe head."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from nimruz_tts.ezafe_head import (
    EzafeClassifier,
    EzafeSentenceHead,
    STRUCT_FEAT_DIM,
    build_structural_features,
    ezafe_candidates,
    is_protected_boundary,
    pool_boundary_features,
    pool_word_states,
    word_byte_spans,
)
from nimruz_tts.g2p_negara import (
    NegaraG2P,
    attach_fa_suffix_to_negara,
    latin_to_negara_phonemes,
    normalize_mixed_text,
    split_latin_fa_suffix,
    split_preserving_segments,
)
from nimruz_tts.textnorm import normalize_for_tts

G2P_V3_DIR = Path("weights/nimruz-g2p-v3")
EZAFE_HEAD_PATH = Path("weights/nimruz-g2p-v4-ezafe/ezafe_head.pt")


def test_mixed_script_suffix_parsing_and_gluing() -> None:
    assert split_latin_fa_suffix("Featureهای") == ("Feature", "های")
    assert split_latin_fa_suffix("Budgetمون") == ("Budget", "مون")
    assert split_latin_fa_suffix("Model‌های") == ("Model", "های")
    assert split_latin_fa_suffix("Emailم") == ("Email", "م")
    assert split_latin_fa_suffix("Budget") is None

    assert attach_fa_suffix_to_negara("fiCer", "های") == "fiCerhAye"
    assert attach_fa_suffix_to_negara("bajet", "مون") == "bajetemun"
    assert attach_fa_suffix_to_negara("leytensi", "مون") == "leytensimun"
    assert attach_fa_suffix_to_negara("imeyl", "م") == "imeylam"
    assert attach_fa_suffix_to_negara("ey pi Ay", "های") == "ey pi AyhAye"

    assert latin_to_negara_phonemes("Featureهای") == "fiCerhAye"
    assert latin_to_negara_phonemes("Budgetمون") == "bajetemun"
    assert latin_to_negara_phonemes("Model‌های") == "modelhAye"
    assert latin_to_negara_phonemes("RTX 3090") == "Ar ti iks si navad"
    assert latin_to_negara_phonemes("v2.4.1") == "vi do noqte CahAr noqte yek"


def test_structured_normalization_v4() -> None:
    assert "منفی چهار ممیز پنج درجه سانتی‌گراد" in normalize_for_tts("دما -4.5°C شد.")
    assert "نوزده درجه سانتی‌گراد" in normalize_for_tts("دمای اتاق ۱۹°C است.")
    assert "صد و نود و دو نقطه صد و شصت و هشت نقطه یک نقطه چهل" in normalize_for_tts("آدرس 192.168.1.40 است.")
    assert normalize_for_tts("هزینه $0.75 شد.") == "هزینه هفتاد و پنج سنت شد."
    assert "دوازده دلار و پنجاه سنت" in normalize_for_tts("مبلغ $12.50 شد.")
    assert "بیست و یک و ربع" in normalize_for_tts("ساعت 21:15 بیا.")
    # Preserve mixed-script tokens intact through normalize_mixed_text
    norm = normalize_mixed_text("یکی از Featureهای مهم Budgetمون روی 192.168.1.1 با -4.5°C است.")
    segs = split_preserving_segments(norm)
    assert ("latin_fa", "Featureهای") in segs
    assert ("latin_fa", "Budgetمون") in segs


def test_ezafe_candidates_never_strip_silent_heh() -> None:
    # Silent-heh words must pair base <-> base+ye, NEVER strip final 'e'
    assert ezafe_candidates("خانه", "xAne") == ("xAne", "xAneye", False)
    assert ezafe_candidates("خانه", "xAneye") == ("xAne", "xAneye", True)
    assert ezafe_candidates("صفحه", "safhe") == ("safhe", "safheye", False)
    # Consonant-heh words pair base <-> base+e
    assert ezafe_candidates("راه", "rAh") == ("rAh", "rAhe", False)
    assert ezafe_candidates("راه", "rAhe") == ("rAh", "rAhe", True)
    # Vowel-final words pair base <-> base+ye
    assert ezafe_candidates("صندلی", "sandali") == ("sandali", "sandaliye", False)
    assert ezafe_candidates("غذا", "qazAye") == ("qazA", "qazAye", True)
    # Diphthong-y words pair base <-> base+e
    assert ezafe_candidates("چای", "CAye") == ("CAy", "CAye", True)
    # Consonant-final words pair base <-> base+e
    assert ezafe_candidates("کتاب", "ketAb") == ("ketAb", "ketAbe", False)
    assert ezafe_candidates("کتاب", "ketAbe") == ("ketAb", "ketAbe", True)
    # Closed-class, superlatives, interjections, explicit written Ezafe abstain
    for w, ph in [
        ("است", "ast"),
        ("بسیار", "besyAr"),
        ("آخرین", "Axarin"),
        ("بزرگ‌ترین", "bozorgtarin"),
        ("وای", "vAy"),
        ("کتابِ", "ketAbe"),
        ("خانه‌ی", "xAneye"),
    ]:
        assert ezafe_candidates(w, ph) is None, (w, ph)


def test_word_byte_spans_and_classifier_shape() -> None:
    text = "این کتاب سنگین روی میز ماند"
    spans = word_byte_spans(text)
    assert [w for w, _, _ in spans] == text.split()
    raw_bytes = text.encode("utf-8")
    for w, bs, be in spans:
        assert raw_bytes[bs:be].decode("utf-8") == w

    enc = torch.randn(len(raw_bytes), 512)
    f2 = pool_boundary_features(enc, spans, [1, 2], window_size=2)
    f4 = pool_boundary_features(enc, spans, [1, 2], window_size=4)
    assert f2.shape == (2, 1024)
    assert f4.shape == (2, 2048)

    head_w2 = EzafeClassifier(d_model=512, hidden_dim=32, window_size=2)
    head_w4 = EzafeClassifier(d_model=512, hidden_dim=32, window_size=4)
    assert head_w2(f2).shape == (2, 2)
    assert head_w4(f4).shape == (2, 2)

    w_states = pool_word_states(enc, spans).unsqueeze(0)
    s_feats = build_structural_features(text, spans).unsqueeze(0)
    assert s_feats.shape == (1, len(spans), STRUCT_FEAT_DIM)
    sent_head = EzafeSentenceHead(d_model=512, attn_dim=128, nhead=4, ffn_dim=256)
    assert sent_head(w_states, s_feats).shape == (1, len(spans) - 1, 2)

    # Protected boundaries: punctuation, IPv4 noqte, temperature darajeye
    p_text = "صدا، تنفس طبیعی"
    p_spans = word_byte_spans(p_text)
    assert is_protected_boundary(p_text, p_spans, 0) is True
    ip_text = "صد و نود و دو نقطه صد"
    ip_spans = word_byte_spans(ip_text)
    assert is_protected_boundary(ip_text, ip_spans, 5) is True
    t_text = "پنج درجه سانتی‌گراد بود"
    t_spans = word_byte_spans(t_text)
    assert is_protected_boundary(t_text, t_spans, 1) is True


@pytest.mark.skipif(
    not (G2P_V3_DIR.exists() and EZAFE_HEAD_PATH.exists()),
    reason="Nimruz G2P-v3 or Ezafe head weights not present",
)
def test_g2p_v4_shared_encoder_end_to_end() -> None:
    g4 = NegaraG2P(
        checkpoint_dir=G2P_V3_DIR,
        device="cpu",
        num_beams=1,
        ezafe_head_path=EZAFE_HEAD_PATH,
    )
    out = g4.convert_batch(
        [
            "این دیوار بلند است.",
            "پشت این دیوار بلند یک کوچه باریک است.",
            "یکی از Featureهای مهم اینه که Budgetمون رو روی RTX 3090 با v2.4.1 تست کنیم.",
            "دمای اتاق -4.5°C بود و سرویس روی آدرس 192.168.1.40 با هزینه $0.75 اجرا شد.",
            "در باغ وحش یک ببر دیدیم و برگه بدون مهر اعتبار ندارد.",
        ],
        normalize=True,
        phonemize_latin=True,
    )
    assert "in divAr boland ast." == out[0]
    assert "poSte in divAre boland" in out[1]
    assert "fiCerhAye" in out[2]
    assert "bajetemun" in out[2]
    assert "Ar ti iks si navad" in out[2]
    assert "vi do noqte CahAr noqte yek" in out[2]
    assert "damAye otAq manfi CahAr momayyez panj darajeye sAntigerAd" in out[3]
    assert "noqteye" not in out[3]
    assert "servis ruye Adrese" in out[3]
    assert "babr" in out[4]
    assert "mohr" in out[4]


@pytest.mark.skipif(
    not (G2P_V3_DIR.exists() and EZAFE_HEAD_PATH.exists()),
    reason="Nimruz G2P-v3 or Ezafe head weights not present",
)
def test_api_frontend_auto_loads_ezafe_head() -> None:
    from nimruz_tts.api.config import APISettings
    from nimruz_tts.api.frontend import TextFrontend

    cfg = APISettings()
    assert cfg.ezafe_head_path is not None and cfg.ezafe_head_path.exists()
    fe = TextFrontend(g2p_dir=G2P_V3_DIR, ezafe_head_path=cfg.ezafe_head_path)
    out = fe.prepare("پشت این دیوار بلند یک کوچه باریک است.")
    assert "poSte in divAre boland" in out
