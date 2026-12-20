import json
from pathlib import Path
import sys

import pytest
import torch
from train import train_caramel as trainer
from train.kaggle_r4 import latest, training_args, REPO, STEPS


def test_notebook_training_config(tmp_path):
    cmd = training_args(tmp_path, "id", None, 10)
    for opt, expected in {"--precision":"fp16", "--health-steps":"20", "--max-steps":str(STEPS),
                          "--batch-size":"1", "--grad-accum":"8", "--text-mode":"phoneme",
                          "--push-to-hub":REPO}.items():
        assert cmd[cmd.index(opt)+1] == expected
    assert "--full-base-lm" in cmd and "--nproc_per_node=2" in cmd
    assert "--resume" not in cmd
    files = {"checkpoints/ckpt_step_000500.safetensors", "checkpoints/ckpt_step_000500.json",
             "checkpoints/ckpt_step_001000.safetensors"}
    assert latest(files)[0] == 500
    assert latest(set()) == (0, None)


def test_portable_training_sources(tmp_path):
    nb = json.loads(Path("kaggle/02_train_caramel2_fa.ipynb").read_text())
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            code = compile("".join(c["source"]), c["id"], "exec")
            if c["id"].endswith("-py"):
                env = {"root": tmp_path}
                exec(code, env)
                path = env["file"]
                assert path.read_bytes() == Path(path.relative_to(tmp_path)).read_bytes()


class Tiny(torch.nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(1.0))
        self.fail = fail
        self.calls = 0

    def forward(self, *inputs, **kwargs):
        self.calls += 1
        loss = self.w ** 2
        if self.fail and self.calls == 39:
            loss = loss * float("nan")
        return {"loss":loss, "diff_loss":loss, "stop_loss":loss * 0}


class Data:
    def __init__(self, schedule_size, skip_rows, **kwargs):
        self.items = [{"source":"mana"}]
        self.index_map = [0] * (schedule_size - skip_rows)
        self.full_mix = True
        self.by_speaker = {}

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        return {key:torch.tensor(1) for key in
                ("text_tokens", "text_mask", "audio_feats", "audio_mask", "loss_mask", "stop_labels")}


def simulate(tmp_path, monkeypatch, fail=False):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Tiny(fail)
    monkeypatch.setattr(trainer.CaramelTorchModel, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(trainer, "apply_caramel_hybrid_lora", lambda *a, **kw: {})
    monkeypatch.setattr(trainer, "CaramelLatentDataset", Data)
    monkeypatch.setattr(trainer, "collate_caramel_batch", lambda batch:batch[0])
    monkeypatch.setattr(sys, "argv", ["train", "--weights-dir", ".", "--data-dir", ".",
        "--out-dir", str(tmp_path), "--max-steps", "22", "--health-steps", "20",
        "--precision", "fp32", "--grad-accum", "2", "--run-id", "test"])
    trainer.main()
    assert model.calls == 44


def test_continuation(tmp_path, monkeypatch, capsys):
    simulate(tmp_path, monkeypatch)
    assert "PASS at step 20" in capsys.readouterr().out
    assert json.loads((tmp_path / "ckpt_step_000022.json").read_text())["step"] == 22


def test_fail_at_20(tmp_path, monkeypatch, capsys):
    with pytest.raises(FloatingPointError):
        simulate(tmp_path, monkeypatch, True)
    assert "PASS at step" not in capsys.readouterr().out
    assert not list(tmp_path.glob("*.safetensors"))


def test_quarantine_keeps_bad_labels_out_of_sampler(tmp_path):
    from tokenizers import Tokenizer, models
    from train.dataset import CaramelLatentDataset
    from data.phonemize_manifests import fingerprint
    from train.kaggle_r4 import LABELS
    tok = tmp_path / "tok.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tok))
    rows = [dict(source="mana", speaker="one", id=str(i), text="سلام") for i in range(2)]
    torch.save(rows, tmp_path / "shard_mana.pt")
    (tmp_path / LABELS).write_text("".join(json.dumps(dict(
        id=r["id"], text_hash=fingerprint(r["text"]), text_phoneme="salAm", exclude=i == 1
    )) + "\n" for i, r in enumerate(rows)))
    ds = CaramelLatentDataset(tmp_path, tok, text_mode="phoneme")
    assert [r["id"] for r in ds.items] == ["0"]
    assert len(next(iter(ds.by_speaker.values()))) == 1


def test_overnight_plan():
    from train.dataset import coverage_schedule, validation_indices
    items = [dict(source=source, text=f"{source}{i}", id=i)
             for source in ("mana", "neyshekar", "nava_yt") for i in range(40)]
    selected, texts = validation_indices(items, 32, 42)
    assert len(selected) == len(texts) == 96
    train = [r for r in items if r["text"] not in texts]
    train.append(dict(source="caramel2_replay"))
    schedule = coverage_schedule(train, 100, 42)
    assert schedule.count(24) == 5
    assert set([i for i in schedule if i != 24][:24]) == set(range(24))
    assert schedule == coverage_schedule(train, 100, 42)
    cmd = training_args(Path("."), "night", None, 10)
    assert cmd[cmd.index("--first-save")+1] == "100"
    assert cmd[cmd.index("--validation-per-source")+1] == "32"
    assert "--coverage" in cmd and STEPS > 10000


def simulate_night(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class NightData(Data):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.validation_samples = [self[0] for _ in range(4)]

    model = Tiny()
    monkeypatch.setattr(trainer.CaramelTorchModel, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(trainer, "apply_caramel_hybrid_lora", lambda *a, **kw: {})
    monkeypatch.setattr(trainer, "CaramelLatentDataset", NightData)
    monkeypatch.setattr(trainer, "collate_caramel_batch", lambda batch:batch[0])
    monkeypatch.setattr(sys, "argv", ["train", "--weights-dir", ".", "--data-dir", ".",
        "--out-dir", str(tmp_path), "--max-steps", "102", "--health-steps", "20",
        "--first-save", "100", "--validation-per-source", "32", "--coverage",
        "--precision", "fp32", "--grad-accum", "2", "--run-id", "test"])
    trainer.main()
    if int(__import__("os").environ.get("RANK", "0")) == 0:
        meta = [json.loads(p.read_text()) for p in sorted(tmp_path.glob("ckpt_step*.json"))]
        assert [m["step"] for m in meta] == [100, 102]
        assert meta[-1]["best_validation_loss"] == min(m["validation_loss"] for m in meta)


def test_night_save_and_continue(tmp_path, monkeypatch):
    simulate_night(tmp_path, monkeypatch)
