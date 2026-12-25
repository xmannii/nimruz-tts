from __future__ import annotations

from nimruz_tts.parsbert_ezafe import HOMOGRAPH_SURFACES, ParsBERTEzafeTagger


def _dummy_tagger(lexicon=None, threshold=0.50) -> ParsBERTEzafeTagger:
    t = ParsBERTEzafeTagger.__new__(ParsBERTEzafeTagger)
    t.threshold = threshold
    t.lexicon = {k: v for k, v in (lexicon or {}).items() if k not in HOMOGRAPH_SURFACES}
    return t


def test_parsbert_apply_strips_false_predicate_and_adds_attributive():
    t = _dummy_tagger(lexicon={"گوشه‌ای": "guSeyi", "گفت‌وگو": "goftogu", "برسد": "beresad"})
    # Predicate: "آن میز چوبی بود" — v3 wrongly guessed "mize", ParsBERT says p=0.05 -> strips to "miz"
    out = t.apply_to_clause("آن میز چوبی بود", "An mize Cubi bud", [0.0, 0.05, 0.02, 0.0])
    assert out == "An miz Cubi bud"

    # Attributive: "آن میز چوبی شکست" — v3 missed "miz", ParsBERT says p=0.95 -> adds "mize"
    out2 = t.apply_to_clause("آن میز چوبی شکست", "An miz Cubi Sekast", [0.0, 0.95, 0.05, 0.0])
    assert out2 == "An mize Cubi Sekast"


def test_parsbert_lexicon_fixes_stems_and_sh_digraph_and_respects_homographs():
    t = _dummy_tagger(lexicon={"گوشه‌ای": "guSeyi", "برسد": "beresad", "ببر": "bebar"})
    # Homograph "ببر" must NOT enter static lexicon
    assert "ببر" not in t.lexicon

    # Repairs gusheyi -> guSeyi, strips false ezafe on زبان before گفت‌وگو, repairs berasad -> beresad
    out = t.apply_to_clause(
        "در گوشه‌ای دیگر زبان گفت‌وگو برسد",
        "dar gusheyi digar zabAne goftogo berasad",
        [0.0, 0.01, 0.01, 0.02, 0.01, 0.0],
    )
    assert out == "dar guSeyi digar zabAn goftogo beresad"


def test_parsbert_protects_punctuation_and_superlatives():
    t = _dummy_tagger()
    # Even if prob is high, never add Ezafe across comma or on superlative "بهترین"
    out = t.apply_to_clause(
        "بهترین زمان، گفتار پیشرفت",
        "behtarin zamAn, goftAre piSraft",
        [0.99, 0.99, 0.05, 0.0],
    )
    assert out == "behtarin zamAn, goftAr piSraft"
