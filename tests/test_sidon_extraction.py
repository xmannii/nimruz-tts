import io
import json
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

from data.extract_latents import sidon_records


def archive(meta):
    buf, audio = io.BytesIO(), io.BytesIO()
    sf.write(audio, np.repeat([0.1, 0.4, 0.7], 16000), 16000, format="FLAC")
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for stem in ("0", "some.name"):
            for ext, raw in (("flac", audio.getvalue()), ("metadata.json", json.dumps(meta).encode())):
                member = tarfile.TarInfo(f"{stem}.{ext}")
                member.size = len(raw)
                tf.addfile(member, io.BytesIO(raw))
    buf.seek(0)
    return tarfile.open(fileobj=buf, mode="r|*")


def test_yodas_timing_identity_and_bounds():
    meta = {"video_id": "abc", "utterances": {"start": [0, 1, -1, 2], "end": [1, 2, 2, 5],
            "text": ["یک", "دو", "خطا", "خطا"]}}
    with archive(meta) as tf:
        rows = list(sidon_records(tf, "yodas2_sidon", "fa000/train-0.tar.gz"))
    assert len(set(r["id"] for r in rows)) == len(rows) == 4
    assert rows[1]["recording_id"] == "abc" and rows[1]["speaker"].endswith(":unknown")
    assert len(rows[1]["wav"]) == 16000 and np.allclose(rows[1]["wav"], .4, atol=.0001)
    assert rows[1]["text"] == "دو"


def test_common_voice():
    with archive({"sentence": "متن فارسی", "client_id": "user"}) as tf:
        rows = list(sidon_records(tf, "cv22_sidon", "fa/train-01.tar.gz"))
    assert len(rows) == 2 and rows[0]["speaker"] == "cv22_sidon:user"
    assert len(rows[0]["wav"]) == 48000


def test_portable_notebook(tmp_path):
    nb = json.loads(Path("kaggle/01_extract_persian_latents.ipynb").read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            code = compile("".join(c["source"]), c["id"], "exec")
            if c["id"].endswith("-py"):
                env = {"root": tmp_path}
                exec(code, env)
                path = env["file"]
                assert path.read_bytes() == Path(path.relative_to(tmp_path)).read_bytes()


def test_resume_atomic_upload(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import huggingface_hub as hub
    import torch
    from data import extract_latents as ex

    remote = tmp_path / "hub"
    remote.mkdir()
    (remote / "silence_patch.pt").touch()
    (remote / "shard_neyshekar_00000.pt").touch()
    manifest = remote / "manifest_neyshekar.jsonl"
    manifest.write_text('{"id":"old","dur":2}\n')
    (remote / "progress_neyshekar.json").write_text('{"completed_files":["p0"]}')
    commits = []

    class Hub:
        def __init__(self, **kwargs):
            pass

        def create_repo(self, *args, **kwargs):
            pass

        def dataset_info(self, *args, **kwargs):
            return SimpleNamespace(private=True, sha=str(len(commits)),
                                   siblings=[SimpleNamespace(rfilename=f.name) for f in remote.iterdir()])

        def create_commit(self, operations, parent_commit, **kwargs):
            assert parent_commit == str(len(commits))
            assert len(operations) == 3
            for op in operations:
                (remote / op.path_in_repo).write_bytes(Path(op.path_or_fileobj).read_bytes())
            commits.append(True)
            return SimpleNamespace(oid=str(len(commits)))

    def items(*args, completed_files, on_file_done, **kwargs):
        assert "p0" in completed_files
        for key in ["old", "new1", "new2"]:
            yield dict(id=key, wav=np.ones(32000, dtype=np.float32)*.2, sr=16000,
                       text="سلام دنیا", speaker="neyshekar:1", style="normal")
        on_file_done("p1")

    monkeypatch.setattr(hub, "HfApi", Hub)
    monkeypatch.setattr(hub, "hf_hub_download", lambda repo, path, **kw: str(remote/path))
    monkeypatch.setattr(ex, "build_source_iterator", items)
    monkeypatch.setattr(ex, "trim_silence", lambda x, sr: x)
    monkeypatch.setattr(ex, "acoustic_metrics", lambda x, sr: dict(hnr=.8, voiced_share=.8))
    monkeypatch.setattr(ex.AudioVAEV2Encoder, "from_checkpoint",
                        lambda *a, **kw: SimpleNamespace(encode_patches=lambda x: torch.zeros(5, 4, 64)))
    monkeypatch.setattr(sys, "argv", ["extract", "--audiovae", "mock", "--sources", "neyshekar",
        "--out-dir", str(tmp_path / "out"), "--push-to-hub", "private/test", "--shard-size", "1"])
    ex.main()
    ex.main()
    assert len(commits) == 2
    assert [json.loads(l)["id"] for l in manifest.read_text().splitlines()] == ["old", "new1", "new2"]
    assert (remote / "shard_neyshekar_00002.pt").exists()
