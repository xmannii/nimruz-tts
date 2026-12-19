"""Speaker conditioning must never use a recording or another target as a reference."""

import pytest
import torch
from tokenizers import Tokenizer, models

from train.dataset import CaramelLatentDataset, REF_AUDIO_START_ID, REF_AUDIO_END_ID, speaker_key


@pytest.mark.parametrize("source,label", [
    ("nava_yt", "nava_yt:recording123"),
    ("yodas2_sidon", "yodas2_sidon:video123"),
    ("cv22_sidon", "cv22_sidon:sh2"),
    ("neyshekar", "neyshekar:neyshekar_spk0"),
    ("neyshekar", "neyshekar:unknown"),
    ("local", "local_0"),
    ("local", None),
])
def test_ambiguous_labels_are_target_only(source, label):
    assert speaker_key({"source": source, "speaker": label}) is None


def make_dataset(tmp_path, labels):
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer))
    rows = [
        {"id": str(i), "source": source, "speaker": label, "text": "سلام",
         "latents": torch.full((2, 4, 64), i + 1, dtype=torch.float16)}
        for i, (source, label) in enumerate(labels)
    ]
    torch.save(rows, tmp_path / "shard_test_00000.pt")
    return CaramelLatentDataset(tmp_path, tokenizer, ref_audio_prob=1, pause_splice_prob=1)


def test_recording_ids_and_singletons_stay_in_training_without_pairing(tmp_path):
    ds = make_dataset(tmp_path, [
        ("nava_yt", "nava_yt:same_recording"), ("nava_yt", "nava_yt:same_recording"),
        ("neyshekar", "123"), ("local", "123"), ("neyshekar", "456"),
    ])
    assert len(ds) == 5
    for i in range(len(ds)):
        sample = ds[i]
        assert REF_AUDIO_START_ID not in sample["text_tokens"]
        assert sample["loss_mask"].sum() == 2
        assert sample["stop_labels"].sum() == sample["stop_labels"][-1] == 1


@pytest.mark.parametrize("source,label", [
    ("mana", "mana:mana_spk0"), ("neyshekar", "neyshekar:45822"),
    ("caramel2_replay", "caramel-2-female"),
])
def test_reference_is_distinct_from_both_spliced_clips(tmp_path, source, label):
    ds = make_dataset(tmp_path, [(source, label)] * 3 + [(source, "other")])
    sample = ds[0]
    assert sample["text_tokens"][0] == REF_AUDIO_START_ID
    assert sample["text_tokens"][3] == REF_AUDIO_END_ID
    assert sample["loss_mask"][:4].sum() == 0
    patches = sample["audio_feats"][:, 0, 0]
    targets = patches[sample["loss_mask"].bool()]
    assert targets[0] == 1
    assert {patches[1].item(), targets[0].item(), targets[-1].item()} == {1, 2, 3}


def test_two_clip_speaker_has_no_reference_after_splicing(tmp_path):
    ds = make_dataset(tmp_path, [("neyshekar", "neyshekar:123")] * 2)
    sample = ds[0]
    assert sample["loss_mask"].sum() > 4
    assert REF_AUDIO_START_ID not in sample["text_tokens"]
