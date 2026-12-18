"""Unit tests for nimruz_tts.textnorm Persian TTS normalizer."""

from nimruz_tts.textnorm import (
    int_to_fa_words,
    normalize_for_scoring,
    normalize_for_tts,
    ordinal_to_fa_words,
)


def test_glyph_and_zwnj_normalization():
    raw = "كتاب‌هاي من خيلي خوب‌اند و مي‌روم"
    out = normalize_for_tts(raw)
    assert "ي" not in out
    assert "ك" not in out
    assert "کتاب\u200cهای" in out
    assert "می\u200cروم" in out


def test_preserves_harakat_and_pause_tags():
    raw = "سلام! <p:500> کتابِ من رویِ میز اَست، شیرِ تازه."
    out = normalize_for_tts(raw, keep_harakat=True)
    assert "<p:500>" in out
    assert "کتابِ" in out
    assert "اَست" in out
    assert "شیرِ" in out


def test_strips_harakat_when_disabled():
    raw = "کتابِ من اَست"
    out = normalize_for_tts(raw, keep_harakat=False)
    assert out == "کتاب من است"


def test_numbers_and_ordinals():
    assert int_to_fa_words(0) == "صفر"
    assert int_to_fa_words(1000) == "هزار"
    assert int_to_fa_words(1850) == "هزار و هشتصد و پنجاه"
    assert int_to_fa_words(-42) == "منفی چهل و دو"
    assert ordinal_to_fa_words(1) == "اول"
    assert ordinal_to_fa_words(3) == "سوم"
    assert ordinal_to_fa_words(23) == "بیست و سوم"
    assert ordinal_to_fa_words(30) == "سی\u200cام"


def test_dates_times_percentages_currency():
    assert "بیست و ششم آذر هزار و چهارصد و پنج" in normalize_for_tts("تاریخ ۱۴۰۵/۰۹/۲۶ است.")
    assert "شانزدهم دسامبر دو هزار و بیست و شش" in normalize_for_tts("2026-12-16")
    assert "پانزده و نیم" in normalize_for_tts("ساعت ۱۵:۳۰ بیا.")
    assert "نه و بیست دقیقه" in normalize_for_tts("ساعت 09:20")
    assert "سی و هفت درصد" in normalize_for_tts("تخفیف ۳۷٪ داریم")
    assert "سه ممیز پنج" in normalize_for_tts("امتیاز 3.5 شد")
    assert "یک میلیون و هشتصد و پنجاه هزار تومان" in normalize_for_tts("مبلغ ۱,۸۵۰,۰۰۰ تومان")


def test_code_switching_preserved():
    raw = "مدل Caramel-2 روی مک‌بوک در 0.2 ثانیه اجرا می‌شود."
    out = normalize_for_tts(raw)
    assert "Caramel-2" in out
    assert "صفر ممیز دو" in out


def test_scoring_normalization():
    ref = "سلام! <p:500> کتابِ من در سال ۱۴۰۵ چاپ شد."
    hyp = "سلام كتاب من در سال هزار و چهارصد و پنج چاپ شد"
    assert normalize_for_scoring(ref) == normalize_for_scoring(hyp)
