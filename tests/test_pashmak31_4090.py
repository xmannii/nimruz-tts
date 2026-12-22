"""Offline launcher, uploader and exact verified-pair regression tests."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import huggingface_hub
import pytest
import torch
from tokenizers import Tokenizer, models

from data.phonemize_manifests import fingerprint
from scripts import pashmak31_4090 as pod
from train import train_caramel as trainer
from train.dataset import CaramelLatentDataset, recording_group_id, speaker_key


def fixture(tmp, pairs=2, fault=None):
    tok = tmp / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tok))
    rows, reviewed = [], []

    def clip(name, src, rec, pos, value):
        row = dict(id=name, text=name, speaker="mana:mana_spk0" if src == "mana" else "unknown",
                   source=src, recording_id=rec, start_sec=pos, end_sec=pos+0.9,
                   latents=torch.full((value, 4, 64), float(value), dtype=torch.float16))
        rows.append(row)
        return dict(id=name, text_hash=fingerprint(name), n_patches=value, recording_id=recording_group_id(row))

    for n in range(pairs):
        mana = n % 2 == 0
        src = "mana" if mana else "yodas2_sidon"
        def add(doc, pos, val):
            key = f"mana:{doc}-{pos}.wav" if mana else f"yodas2_sidon:fa:{doc}:{pos}"
            return clip(key, src, f"{src}:{doc}", pos, val)
        reviewed.append(dict(approved=True, same_speaker_verified=True, boundary_verified=True,
                             reviewer="synthetic", identity_evidence="synthetic test",
                             boundary_evidence="synthetic test", previous=add(2*n, 0, 4),
                             target=add(2*n, 1, 5), reference=add(2*n+1, 0, 3),
                             speaker_id="mana:mana_spk0" if mana else "reviewed:test"))
    held = clip("held", "mana", "held", 0, 2)
    (tmp / "val").write_text(json.dumps(held))
    (tmp / "phones").write_text("\n".join(json.dumps(dict(id=r["id"], text_hash=fingerprint(r["text"]),
                                                         text_phoneme="salAm.")) for r in rows))
    clip("replay", "caramel2_replay", "en", 0, 3)
    if fault:
        fault(reviewed, rows)
    torch.save(rows, tmp / "shard_test.pt")
    (tmp / "pairs").write_text("\n".join(map(json.dumps, reviewed)))
    return CaramelLatentDataset(tmp, tok, coverage=True, text_mode="phoneme", phoneme_map_path=tmp/"phones",
                                frozen_val_path=tmp/"val", continuation_prob=.04, verified_pairs=tmp/"pairs",
                                schedule_size=25 * pairs, ref_audio_prob=0, pause_splice_prob=0)


def test_full_verified_schedule(tmp_path):
    ds = fixture(tmp_path, 640)
    assert len(ds) == 16000 and len(ds.verified_plan) == 640
    assert ds.runtime_stats["total_items"] == 0
    assert sum(ds.items[i]["source"] == "caramel2_replay" for i in ds.index_map) == 800
    for pos in range(len(ds)):
        item = ds[pos]
        if pos in ds.verified_plan:
            assert item["text_tokens"][0] == 103 and item["text_tokens"][4] == 104
            assert item["stop_labels"].sum() == 1 and item["stop_labels"][-1] == 1
            assert item["loss_mask"].sum() == 5 and item["loss_mask"][-5:].min() == 1
            assert item["audio_feats"][1:4].min() == 3 and item["audio_feats"][-9:-5].min() == 4
    assert ds.runtime_stats["cont_no_ref"] == 0 and ds.runtime_stats["cont_with_ref"] == 640
    assert ds.pair_stats()["actual_by_speaker"] == {"mana:mana_spk0":320, "reviewed:test":320}
    assert ds.pair_stats()["actual_share"] == .04
    assert speaker_key(ds.items[3]) is None


@pytest.mark.parametrize("fault, reason", [
    (lambda r, items: r[0].update(approved=False), "unapproved"),
    (lambda r, items: r[1].update(speaker_id="reviewed:unknown"), "unverified"),
    (lambda r, items: r[0]["target"].update(text_hash="bad"), "stale"),
    (lambda r, items: r[1]["reference"].update(id="held"), "outside training"),
    (lambda r, items: items[2].update(_allowlist_target_only=True), "target-only"),
    (lambda r, items: items[4].update(start_sec=8), "order"),
    (lambda r, items: r[0].update(reference=r[0]["previous"]), "self reference"),
    (lambda r, items: r[1].update(boundary_verified=False), "unapproved"),
    (lambda r, items: r.pop(), "unique verified"),
])
def test_rejection(tmp_path, fault, reason):
    with pytest.raises(ValueError, match=reason):
        fixture(tmp_path, fault=fault)


@pytest.mark.parametrize("phase", [1, 2])
def test_runner_parses_without_training(tmp_path, phase, monkeypatch):
    args = NS(phase=phase, work=tmp_path, pairs=tmp_path/"pairs", parent_step=2000)
    cmd = pod.command(args)
    assert "--pashmak3" not in cmd and "--resume" not in cmd
    assert ("--init-from" in cmd) == (phase == 2)
    assert ("--verified-pairs" in cmd) == (phase == 2)
    assert cmd[cmd.index("--continuation-prob")+1] == ("0" if phase == 1 else "0.04")
    assert cmd[cmd.index("--max-steps")+1] == ("6500" if phase == 1 else "1000")
    monkeypatch.setattr(sys, "argv", cmd[3:])
    def stop():
        raise RuntimeError("parsed")
    monkeypatch.setattr(trainer, "setup_distributed", stop)
    with pytest.raises(RuntimeError, match="parsed"):
        trainer.main()


def test_approval_required_for_phase_two(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pod", "run", "--phase", "2"])
    with pytest.raises(SystemExit):
        pod.main()
    with pytest.raises(ValueError):
        pod.validate_parent({"step": 2000, "run_id": "pashmak3-main-4090-v1"}, 2000)


def test_upload_checked_and_retry_is_idempotent(tmp_path, monkeypatch):
    weight = tmp_path / "example.safetensors"
    weight.write_bytes(b"test")
    state = weight.with_suffix(".json")
    state.write_bytes(b"{}")
    head = NS(sha="before", private=True, siblings=[])
    commits = []
    def commit(**kw):
        assert kw["parent_commit"] == "before"
        commits.append(kw)
        head.siblings = [
            NS(rfilename="checkpoints/" + weight.name, lfs=NS(sha256=pod.digest(weight))),
            NS(rfilename="checkpoints/" + state.name, lfs=None,
               blob_id=hashlib.sha1(b"blob 2\0{}").hexdigest())]
        head.sha = "after"
        return NS(oid=head.sha)
    api = NS(model_info=lambda *a, **kw: head, create_commit=commit)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kw: api)
    def upload():
        trainer.push_ckpt_to_hub("test/repo", weight, state, None, verify=True)
    upload()
    upload()
    head.siblings[0].lfs.sha256 = "wrong"
    with pytest.raises(FileExistsError):
        upload()
    head.private = False
    with pytest.raises(PermissionError):
        upload()
    assert len(commits) == 1
