import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data import recover_neyshekar as audit
from scripts.build_recovery_notebook import build


def row(uid="neyshekar:1", control=False):
    return dict(id=uid, text_hash=audit.fingerprint("سلام"), text="سلام", dur=2.0,
                speaker="neyshekar:example", hnr=.81 if control else .64,
                bank_group=True, control=control)


def good():
    return dict(cer=.03, periodicity=.91, periodic_share=.8, contrast_db=26.,
                active_share=.75, clip_share=0., pitch_hz=98.)


def test_equal_support_across_pitch_and_silence():
    t = np.arange(32000) / 16000
    for hz in (90, 98, 120, 200, 240):
        r = audit.acoustics(.12 * np.sin(2 * np.pi * hz * t))
        assert r["periodicity"] > .99
        assert r["pitch_hz"] == pytest.approx(hz, abs=2)
    assert audit.acoustics(t * 0)["periodicity"] == 0
    assert audit.acoustics(np.random.default_rng(7).normal(0, .1, len(t)))["periodicity"] < .5
    with pytest.raises(ValueError):
        audit.acoustics(t * np.nan)


def test_pitch_does_not_decide_eligibility():
    for pitch in [80, 130, 225, None]:
        assert audit.classify(row(), dict(good(), pitch_hz=pitch)) == "review"
    for changes in (dict(cer=.4), dict(clip_share=.1), dict(active_share=.1),
                    dict(periodicity=.4), dict(contrast_db=2), dict(periodic_share=.25)):
        assert audit.classify(row(), dict(good(), **changes)) == "hold"
    assert audit.classify(row(control=True), good()) == "control"


def test_bad_recorder_or_text_cannot_reach_decode(monkeypatch):
    # No torch or network needed for the metadata guards.
    monkeypatch.setitem(sys.modules, "data.extract_latents",
                        SimpleNamespace(resample_16k=None, trim_silence=None))
    with pytest.raises(ValueError, match="recorder_mismatch"):
        audit.prepare(row(), dict(speaker_id="wrong"))
    with pytest.raises(ValueError, match="source_text_mismatch"):
        audit.prepare(row(), dict(speaker_id="example", text="درود"))


def test_report_separates_controls_and_blocks_partial_rows(tmp_path):
    a, b = row(), row("neyshekar:2", True)
    pool = {r["id"]: r for r in [a, b]}
    parts = tmp_path / "parts"
    parts.mkdir()
    first, second = audit.record(a, good(), "review"), audit.record(b, good(), "control")
    audit.write_rows(parts / "a.jsonl", [first])
    with pytest.raises(ValueError, match="partial"):
        audit.report(tmp_path, pool, {}, complete=True)
    for bad in (first, dict(second, status="review"), dict(second, approved=True),
                dict(second, text_hash="wrong"), dict(second, speaker="different")):
        audit.write_rows(parts / "b.jsonl", [bad])
        with pytest.raises(ValueError):
            audit.report(tmp_path, pool, {}, complete=True)
    audit.write_rows(parts / "b.jsonl", [second])
    summary = audit.report(tmp_path, pool, {}, complete=True)
    assert summary["approved_h"] == 0 and summary["review_clips"] == 1
    assert list(audit.entries(tmp_path / "review_queue.jsonl")) == [first]
    assert first["approved"] is False


def test_portable_notebook():
    notebook = build()
    path = Path(__file__).resolve().parents[1] / "kaggle/08_recover_neyshekar.ipynb"
    assert json.loads(path.read_text()) == notebook
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            compile("".join(cell["source"]), cell["id"], "exec")
