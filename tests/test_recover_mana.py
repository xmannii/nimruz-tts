import json
from pathlib import Path
import subprocess
import zipfile

import pytest

from data import recover_mana as mana
from scripts import build_mana_notebook as builder


def raw(i=1):
    return {"file name": f"42-{i}.wav", "duration": 3.5, "transcript": f"روز خوبی داریم {i}",
            "match quality": "HIGH"}


def fixture():
    src = [raw(), raw(2)]
    row = mana.candidate(1, src[1])
    spec = builder.part_spec(src, [row])
    row.update(part=18, approved=False, status="review", idx=0, n_patches=22, dur=3.5,
               cer=.05, active_share=.6, clip_share=0., periodicity=.85,
               contrast_db=22., periodic_share=.8, reason="")
    return src, spec, row


def test_plan_masks():
    plan = json.loads(mana.PLAN.read_text())
    assert (plan["source"], plan["baseline"]) == (mana.REV, mana.SNAPSHOT)
    assert set(map(int, plan["parts"])) == set(range(17, 70))
    assert sum(s["count"] for s in plan["parts"].values()) == 58768
    for part, spec in plan["parts"].items():
        offsets = mana.positions(spec)
        assert len(offsets) == spec["count"] and max(offsets) < spec["rows"]
        if int(part) == 17:
            assert min(offsets) >= 867 and len(offsets) == 223


def test_metadata_and_split_are_strict():
    src, spec, row = fixture()
    assert [r["id"] for r in mana.select(18, src, spec)] == [row["id"]]
    for p in (16, 17, 70, 77):
        with pytest.raises(ValueError):
            mana.select(p, src, spec)
    for key, value in (("file name", "new.wav"), ("transcript", "متن دیگر"),
                       ("match quality", "MIDDLE"), ("match quality", "REJECT")):
        with pytest.raises(ValueError):
            mana.select(18, [src[0], dict(src[1], **{key: value})], spec)


def test_freeze_and_exclusions():
    raw_parts = {p: [] for p in range(1, 70)}
    boundary = dict(raw(42), **{"file name": "335-31.wav"})
    raw_parts[17] = [raw(99)] * 866 + [boundary, raw(10)]
    raw_parts[18] = [raw(i) for i in range(1, 7)]
    raw_parts[19] = [raw(3), dict(raw(7), **{"match quality": "REJECT"}),
                     dict(raw(8), transcript=raw(6)["transcript"])]
    held = {mana.candidate(0, raw(1))["text_hash"]}
    seen = {builder.text_key(mana.candidate(0, raw(2))["text"])}
    chosen = builder.selection(raw_parts, {"mana:42-4.wav"}, held, seen)
    assert {r["id"] for group in chosen.values() for r in group} == {
        "mana:42-5.wav", "mana:42-6.wav", "mana:42-10.wav"}


def test_recovery_gate_and_partial_summary(tmp_path):
    src, spec, row = fixture()
    assert mana.decision(dict(row, hnr=.37, pitch_hz=90)) == ("review", "")
    for key, value in (("clip_share", .001), ("periodicity", .79), ("cer", .11),
                       ("contrast_db", 19.), ("active_share", .34), ("periodic_share", .59)):
        assert mana.decision(dict(row, **{key: value}))[0] == "hold"
    mana.validate_rows([row], spec, 18)
    for bad in ([], [dict(row, approved=True)], [dict(row, idx=7)], [dict(row, cer=.2)],
                [dict(row, status="hold")], [dict(row, text="دیگر")]):
        with pytest.raises(ValueError):
            mana.validate_rows(bad, spec, 18)
    s = mana.report(tmp_path, [row], [18], {"18":spec, "19":spec}, "test")
    assert not s["complete"] and s["review"] == 1 and s["approved"] == 0
    with pytest.raises(ValueError):
        mana.report(tmp_path, [row, row], [18, 19], {"18":spec, "19":spec}, "test")


def test_resume_hashes_and_prefetch(tmp_path, monkeypatch):
    _, spec, row = fixture()
    mana.write_rows(tmp_path / "scores.jsonl", [row])
    pt = tmp_path / "candidates.pt"
    pt.write_bytes(b"sample")
    hashes = {f.name:mana.sha(f) for f in tmp_path.iterdir()}
    (tmp_path / "complete.json").write_text(json.dumps(dict(run_id="a", part=18, files=hashes)))
    assert mana.verify(tmp_path, spec, 18, "a") == [row]
    with pytest.raises(ValueError):
        mana.verify(tmp_path, spec, 18, "b")
    pt.write_bytes(b"broken")
    with pytest.raises(ValueError):
        mana.verify(tmp_path, spec, 18, "a")

    def fake_download(i, cache):
        cache.mkdir()
        p = cache / "data"
        p.write_text(str(i))
        return p

    monkeypatch.setattr(mana, "download", fake_download)
    paths = []
    for i, p in mana.prefetch([17, 18]):
        assert p.read_text() == str(i)
        assert not any(q.exists() for q in paths)
        paths.append(p)
    assert len(paths) == 2 and not any(q.exists() for q in paths)


def test_pod_notebook_parity(tmp_path):
    nb = builder.build()
    path = Path(__file__).resolve().parents[1] / "kaggle/09_recover_mana.ipynb"
    assert json.loads(path.read_text()) == nb
    env = {"root":tmp_path}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            source = "".join(cell["source"])
            compile(source, cell["id"], "exec")
            if source.startswith("path = root /"):
                exec(source, env)
    bundle = tmp_path / "pod.zip"
    builder.package(bundle)
    with zipfile.ZipFile(bundle) as z:
        for name, code in builder.sources().items():
            assert (tmp_path/name).read_text() == code
            assert z.read("mana09_runner/" + name).decode() == code
        subprocess.run(["bash", "-n"], input=z.read("mana09_runner/run.sh"), check=True)


def test_run_resume_and_private_archive(tmp_path, monkeypatch):
    """Exercise the complete 53-part control flow without models or network."""
    import sys
    from types import SimpleNamespace

    plans, staged = {}, {}
    for p in range(17, 70):
        _, spec, row = fixture()
        row.update(id=f"mana:{p}-1.wav", part=p, text=f"مدرک {p}")
        row["text_hash"] = mana.fingerprint(row["text"])
        spec["digest"] = mana.digest([row])
        plans[str(p)] = spec
        staged[p] = row
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(source=mana.REV, baseline=mana.SNAPSHOT, parts=plans)))
    monkeypatch.setattr(mana, "PLAN", plan)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda n: "fixture"),
        set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **kw: "test"))
    monkeypatch.setitem(sys.modules, "nimruz_tts.vae_encoder", SimpleNamespace(
        AudioVAEV2Encoder=SimpleNamespace(from_checkpoint=lambda *a, **kw: None)))
    monkeypatch.setattr(mana, "make_recognizer", lambda: None)
    monkeypatch.setattr(mana, "prefetch", lambda parts: ((p, None) for p in parts))
    calls = []
    def fake_process(file, part, spec, folder, *args):
        calls.append(part)
        mana.write_rows(folder / "scores.jsonl", [staged[part]])
        (folder / "candidates.pt").write_bytes(b"fixture")
    monkeypatch.setattr(mana, "process", fake_process)
    dest = tmp_path / "mana09"
    archive = tmp_path / "pashmak_mana_09.zip"
    summary = mana.run(dest, max_parts=2)
    assert not summary["complete"] and not archive.exists() and calls == [17, 18]
    summary = mana.run(dest)
    assert summary["complete"] and summary["processed"] == 53 and calls == list(range(17, 70))
    with zipfile.ZipFile(archive) as z:
        assert "parts/069/candidates.pt" in z.namelist() and not z.testzip()
        assert json.loads(z.read("summary.json"))["approved"] == 0
