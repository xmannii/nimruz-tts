"""Unit tests for the clause-preserving Negara v7.1 frontend and phoneme-mode dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from nimruz_tts.g2p_negara import (
    DEFAULT_NEGARA_DIR,
    NegaraG2P,
    join_segments,
    split_preserving_segments,
    surface_words,
)
from train.dataset import CaramelLatentDataset


def test_split_preserves_pauses_punct_and_latin() -> None:
    s = "یه ثانیه صبر کن، <p:500> مدل Caramel-2 روی مک‌بوک با MLX عالیه!"
    segs = split_preserving_segments(s)
    kinds = [k for k, _ in segs]
    vals = [v for _, v in segs]
    assert "pause" in kinds and "<p:500>" in vals
    assert ("punct", ",") in segs
    assert ("punct", "!") in segs
    assert ("latin", "Caramel-2") in segs
    assert ("latin", "MLX") in segs


def test_join_segments_attaches_punctuation_cleanly() -> None:
    rebuilt = join_segments([
        ("persian", "salAm"),
        ("punct", "!"),
        ("persian", "xubi"),
        ("punct", "?"),
        ("pause", "<p:500>"),
        ("latin", "Caramel-2"),
        ("punct", "."),
    ])
    assert rebuilt == "salAm! xubi? <p:500> Caramel-2."


def test_surface_words_preserves_zwnj() -> None:
    assert surface_words("پخش می‌شود، خوب!") == ["پخش", "می‌شود", "خوب"]


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights not downloaded")
def test_negara_v71_end_to_end_and_overrides() -> None:
    g2p = NegaraG2P(checkpoint_dir=DEFAULT_NEGARA_DIR, device="cpu", num_beams=1)
    out = g2p.convert("سلام! <p:500> مدل پشمک روی Caramel-2 در 0.2 ثانیه اجرا می‌شود.")
    assert "<p:500>" in out
    assert "Caramel-2" in out
    assert "paSmak" in out
    assert "momayyez" in out
    assert "v1.5 bA Caramel-2" in g2p.convert("این نسخه v1.5 با Caramel-2 کار می‌کنه.")
    assert out.endswith(".")
    assert "!" in out


def test_dataset_phoneme_mode_and_replay_passthrough(tmp_path: Path) -> None:
    tok_path = Path("weights/caramel-2/tokenizer.json")
    if not tok_path.exists():
        pytest.skip("Caramel-2 tokenizer not present")

    fa_rows = [
        {"id": "mana:1", "source": "mana", "speaker": "mana:s0", "lang": "fa", "style": "normal",
         "text": "سلام دنیا", "text_harakat": "", "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
        {"id": "mana:2", "source": "mana", "speaker": "mana:s0", "lang": "fa", "style": "normal",
         "text": "هوا خوب است", "text_harakat": "", "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
    ]
    en_rows = [
        {"id": "replay:1", "source": "caramel2_replay", "speaker": "caramel-2-female", "lang": "en", "style": "normal",
         "text": "Hello world.", "text_harakat": "", "latents": torch.zeros((8, 4, 64), dtype=torch.float16)},
    ]
    torch.save(fa_rows, tmp_path / "shard_mana_00000.pt")
    torch.save(en_rows, tmp_path / "shard_replay_00000.pt")
    (tmp_path / "phonemes_negara_v71_r4.jsonl").write_text(
        json.dumps({"id": "mana:1", "text_phoneme": "salAm donyA"}) + "\n"
        + json.dumps({"id": "mana:2", "text_phoneme": "havA xub ast"}) + "\n",
        encoding="utf-8",
    )

    ds = CaramelLatentDataset(
        data_dir=tmp_path,
        tokenizer_path=tok_path,
        source_weights={"mana": 1, "caramel2_replay": 1},
        ref_audio_prob=0.0,
        pause_splice_prob=0.0,
        text_mode="phoneme",
    )
    assert ds._resolve_text(ds.items[0]) == "salAm donyA"
    assert ds._resolve_text(ds.items[2]) == "Hello world."
    sample = ds[0]
    assert int(sample["stop_labels"].sum().item()) == 1


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights unavailable")
def test_spoken_persian_regressions():
    g = NegaraG2P()
    prompts = ["من رفتم خونه که کتابم رو بردارم.", "بیا بریم یه قهوه بخوریم.",
               "اِ... <p:200> صبر کن.", "در 0.2 ثانیه", "می‌خوایم درباره یه موضوع صحبت کنیم.",
               "فردا به سفر می‌رویم.", "کره زمین گرد است.", "کره را روی نان بمال."]
    out = g.convert_batch(prompts)
    assert "raftam xune" in out[0]
    assert "berim" in out[1]
    assert out[2].startswith("e... <p:200>")
    assert "sefr momayyez do" in out[3]
    assert "mixAym darbAreye ye " in out[4]
    assert "safar" in out[5]
    assert out[6].startswith("koreye") and out[7].startswith("kare ")
    assert g.convert("میخوام") == "mixAm"
    assert g._apply_overlay("خونه من", "xAneye man") == "xuneye man"
    assert g.convert("خب... <p:200>") == "xob... <p:200>"


def test_english_version_numbers_and_persian_decimal():
    from nimruz_tts.g2p_negara import normalize_mixed_text
    raw = "روی iPhone 15 و Python 3.11 با GPT-4 و v1.5 در 0.2 ثانیه <p:500> اجرا شد."
    parts = split_preserving_segments(normalize_mixed_text(raw))
    assert [v for k, v in parts if k == "latin"] == ["iPhone 15", "Python 3.11", "GPT-4", "v1.5"]
    assert ("pause", "<p:500>") in parts
    assert any("صفر ممیز دو" in v for k, v in parts if k == "persian")


def test_repairs_and_word_boundaries():
    from nimruz_tts.fa_pronunciation import contextual, join_verbs
    from nimruz_tts.g2p_negara import suspect
    assert join_verbs("می تونم میان مردم") == "می‌تونم میان مردم"
    assert contextual(["نه", "درصد"], 0, "na") == "noh"
    assert contextual(["نه", "من"], 0, "na") == "na"
    assert contextual(["گِل"], 0, "gol") == "gel"
    assert contextual(["کره", "زمین"], 0, "kare") == "koreye"
    assert contextual(["کره", "محلی"], 0, "kore") == "kareye"
    assert not suspect("بیا بیا", "biyA biyA")
    assert suspect("بیا اینجا", "biyA injA biyA injA")
    assert suspect("سلام", "")


def test_retry_preserves_intentional_repetition(monkeypatch):
    g = object.__new__(NegaraG2P)
    g.custom_overrides, g.overlay_rules, g.num_beams = {}, {}, 1
    assert g._apply_overlay("از او", "az ou ou") == "az ou"
    assert g._apply_overlay("آره آره", "Are Are") == "Are Are"

    def decode(spans, size, beams):
        for span in spans:
            if span == "آره آره":
                yield span, "Are Are"
            elif span == "بیا اینجا":
                yield span, "biyA injA" if beams == 5 else "biyA injA biyA injA"
            elif span == "سلام دنیا":
                yield span, "salAm donyA salAm donyA"
            else:
                yield span, {"سلام": "salAm", "دنیا": "donyA"}[span]
    monkeypatch.setattr(g, "_decode", decode)
    assert g.convert_batch(["آره آره", "بیا اینجا", "سلام دنیا"]) == ["Are Are", "biyA injA", "salAm donyA"]


def test_sidecar_resume_and_changed_text(monkeypatch, tmp_path):
    import sys
    from data import phonemize_manifests as pm
    manifest = tmp_path / "manifest_mana.jsonl"
    out = tmp_path / "phonemes_negara_v71_r4.jsonl"
    calls = []

    class Fake:
        def __init__(self, **kw):
            pass

        def convert_batch(self, texts, **kw):
            calls.extend(texts)
            return [{"سلام": "salAm", "دنیا": "donyA", "تکرار": "bad " * 8}[t] for t in texts]

    monkeypatch.setattr(pm, "NegaraG2P", Fake)
    monkeypatch.setattr(sys, "argv", ["test", "--data-dir", str(tmp_path)])
    for word in ("سلام", "سلام", "دنیا"):
        manifest.write_text(json.dumps({"id": "clip", "text": word}))
        pm.main()
    assert calls == ["سلام", "دنیا"]
    assert json.loads(out.read_text())["text_phoneme"] == "donyA"
    manifest.write_text(json.dumps({"id": "clip", "text": "تکرار"}))
    with pytest.raises(RuntimeError, match="suspect labels"):
        pm.main()
    assert out.with_suffix(".review.tsv").exists()
    assert json.loads(out.read_text())["text_phoneme"] == "donyA"


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights unavailable")
def test_labels_to_loader_and_stale_guard(tmp_path, monkeypatch):
    import sys
    from data.phonemize_manifests import main
    tok = Path("weights/caramel-2/tokenizer.json")
    if not tok.exists():
        pytest.skip("Local Caramel tokenizer unavailable")
    texts = ["توی این خونه نمی‌تونم کار کنم.", "با Python 3.11 کار می‌کنم.", "نه درصد باقی مونده."]
    rows = [dict(id=f"mana:{i}", source="mana", speaker="mana:s0", lang="fa",
                 style="normal", text=t, text_harakat="") for i, t in enumerate(texts)]
    manifest = tmp_path / "manifest_mana.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        r["latents"] = torch.zeros((8, 4, 64), dtype=torch.float16)
    shard = tmp_path / "shard_mana_00000.pt"
    torch.save(rows, shard)
    monkeypatch.setattr(sys, "argv", ["test", "--data-dir", str(tmp_path), "--device", "cpu"])
    main()
    kwargs = dict(data_dir=tmp_path, tokenizer_path=tok, source_weights={"mana": 1},
                  ref_audio_prob=0, pause_splice_prob=0, text_mode="phoneme")
    ds = CaramelLatentDataset(**kwargs)
    assert "Python 3.11" in ds._resolve_text(ds.items[1])
    assert int(ds[0]["stop_labels"].sum()) == 1
    rows[0]["text"] = "تغییر"
    torch.save(rows, shard)
    with pytest.raises(ValueError, match="Stale phoneme"):
        CaramelLatentDataset(**kwargs)


def test_r4_alignment_and_context():
    from nimruz_tts.g2p_negara import aligned_words, suspect
    from nimruz_tts.fa_pronunciation import contextual
    assert aligned_words("تجربه ی من") == ["تجربهٔ", "من"]
    assert aligned_words("حرف ی") == ["حرف", "ی"]
    assert suspect("امسال نمایشگاه کتاب شروع شد", "emsAl namAyeSgAhe ketAb bAz Sod")
    assert suspect("ما روز خوبی داشتیم", "mA ruz mA ruz")
    assert not suspect("دو بار دو بار", "do bAr do bAr")
    assert contextual(["بهت", "گفتم"], 0, "boht") == "behet"
    assert contextual(["بهت", "و", "حیرت"], 0, "boht") == "boht"
    assert contextual(["سال‌ها"], 0, "sAlhAhA") == "sAlhA"
    assert contextual(["درس"], 0, "darsad") == "dars"
    assert contextual(["درصد"], 0, "darsad") == "darsad"


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights unavailable")
def test_r4_model_preserves_content():
    g = NegaraG2P()
    result = g.convert_batch(["دارم بهت می‌گم.", "از وقتی‌که این نظرسنجی در سال دو هزار و نه شروع شد",
                              "یه تجربه ی تازه بود.", "پروژه با Python 3.11 شروع شد."])
    assert "behet" in result[0]
    assert "Soru" in result[1]
    assert "tajrobe" in result[2]
    assert "Python 3.11" in result[3] and "Soru" in result[3]


def test_final_clause_numbers():
    from nimruz_tts.fa_pronunciation import finish_clause
    assert finish_clause("دو هزار و نه شروع شد".split(), "do hezAr va na Soru Sod") == "do hezAr va noh Soru Sod"
    assert finish_clause(["نه", "من"], "na man") == "na man"
    assert finish_clause(["جی", "دی", "پی"], "jiday pi") == "ji di pi"


def test_r4_phrase_repair_preserves_repetition():
    from nimruz_tts.fa_pronunciation import finish_clause
    assert finish_clause(["کرمان"], "keremAn") == "kermAn"
    assert finish_clause(["خب", "ولی"], "xob xab vali") == "xob vali"
    assert finish_clause(["خب", "خب"], "xob xob") == "xob xob"


def test_latin_to_negara_phonemes_prevents_symbol_collision():
    from nimruz_tts.g2p_negara import latin_to_negara_phonemes
    assert latin_to_negara_phonemes("Caramel-2") == "kArAmel do"
    assert latin_to_negara_phonemes("MLX") == "em el iks"
    assert latin_to_negara_phonemes("Pashmak-1") == "paSmak yek"
    assert latin_to_negara_phonemes("RTX 4090") == "Ar ti iks CahAr hezAr o navad"
    assert latin_to_negara_phonemes("Python 3.11") == "pAyton se momayyez yAzdah"
    assert latin_to_negara_phonemes("v1.5") == "vi yek momayyez panj"
    assert latin_to_negara_phonemes("GPT-4") == "ji pi ti CahAr"
    # Fallback words never leak colliding Negara C (=چ) or raw x (=خ)
    fb = latin_to_negara_phonemes("CloudBox")
    assert "C" not in fb and "x" not in fb and "ks" in fb


@pytest.mark.skipif(not (DEFAULT_NEGARA_DIR / "model.safetensors").exists(), reason="Negara weights unavailable")
def test_convert_phonemize_latin_inference_mode():
    g = NegaraG2P()
    mixed = g.convert(
        "مدل Caramel-2 روی مک‌بوک با MLX در 0.2 ثانیه اجرا می‌شود.",
        normalize=True,
        phonemize_latin=True,
    )
    assert "kArAmel do" in mixed
    assert "em el iks" in mixed
    assert "Caramel-2" not in mixed
    assert "MLX" not in mixed
    # Pure English input passes through untouched even when phonemize_latin=True
    assert g.convert("Hello Caramel-2 on MLX.", normalize=True, phonemize_latin=True) == "Hello Caramel-2 on MLX."
