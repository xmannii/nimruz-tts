"""Cache safety and training/serving parity for phoneme-mode Pashmak runs."""
import json
import sys
from pathlib import Path

import pytest

from data import phonemize_manifests as pm


def test_sidecar_rejects_stale_and_legacy_rows(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights1")
    head = tmp_path / "head.pt"
    head.write_bytes(b"head1")
    manifest = tmp_path / "manifest_mana.jsonl"
    manifest.write_text(json.dumps({"id": "c", "text": "سلام"}))
    out = tmp_path / "new.jsonl"
    legacy = dict(id="c", text_hash=pm.fingerprint("سلام"), text_phoneme="wrong")
    out.write_text(json.dumps(legacy))
    out.with_suffix(".partial").write_text(json.dumps(legacy) + "\n")
    calls = []

    class Fake:
        def __init__(self, **kwargs):
            self.head = kwargs["ezafe_head_path"]

        def convert_batch(self, texts, **kwargs):
            calls.append((self.head, kwargs["phonemize_latin"]))
            return ["salAm"]

    monkeypatch.setattr(pm, "NegaraG2P", Fake)
    argv = ["test", "--data-dir", str(tmp_path), "--out", str(out), "--negara-dir", str(model)]
    monkeypatch.setattr(sys, "argv", argv)
    pm.main()
    old = json.loads(out.read_text())
    assert old["text_phoneme"] == "salAm"
    pm.main()
    argv.extend(["--ezafe-head", str(head), "--phonemize-latin"])
    pm.main()
    assert json.loads(out.read_text())["frontend_sha256"] != old["frontend_sha256"]
    pm.main()
    head.write_bytes(b"head2")
    pm.main()
    argv.pop()
    pm.main()
    (model / "model.safetensors").write_bytes(b"weights2")
    pm.main()
    assert calls == [(None, False), (head, True), (head, True), (head, False), (head, False)]


def test_head_requires_separate_output(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["test", "--data-dir", str(tmp_path), "--ezafe-head", "head.pt"])
    with pytest.raises(SystemExit):
        pm.main()


def test_actual_v41_sidecar_matches_api(tmp_path, monkeypatch):
    from nimruz_tts.api.frontend import TextFrontend
    model = Path("weights/nimruz-g2p-v3")
    head = Path("weights/nimruz-g2p-v4-ezafe/ezafe_head.pt")
    if not head.exists() or not (model / "model.safetensors").exists():
        pytest.skip("Local G2P weights unavailable")
    texts = ["این کتاب تازه روی میز است.", "صدای باران آرام بود.", "مدل رو روی GPU تست کردم.",
             "در سال‌های اخیر، فناوری تبدیل متن به گفتار پیشرفت شگفت‌انگیزی کرده است."]
    (tmp_path / "manifest_mana.jsonl").write_text("".join(
        json.dumps({"id": str(i), "text": t}) + "\n" for i, t in enumerate(texts)))
    out = tmp_path / "new.jsonl"
    monkeypatch.setattr(sys, "argv", ["test", "--data-dir", str(tmp_path), "--negara-dir", str(model),
                                     "--device", "cpu", "--ezafe-head", str(head), "--phonemize-latin",
                                     "--out", str(out)])
    pm.main()
    front = TextFrontend(model, ezafe_head_path=head)
    assert [json.loads(line)["text_phoneme"] for line in out.read_text().splitlines()] == [
        front.prepare(t) for t in texts]
