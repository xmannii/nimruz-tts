from collections import Counter

import pytest
from torch.utils.data.distributed import DistributedSampler

from train.dataset import mixed_indices


def test_full_schedule_and_ddp_resume():
    sizes = {"mana": 18432, "neyshekar": 32332, "nava_yt": 6556, "caramel2_replay": 800}
    items = [{"source": name} for name, size in sizes.items() for _ in range(size)]
    plan = mixed_indices(items, 4500 * 16, seed=42)
    assert Counter(items[i]["source"] for i in plan) == {
        "mana": 28800, "neyshekar": 32400, "nava_yt": 7200, "caramel2_replay": 3600
    }
    assert len(set(plan)) == len(items)
    for source, size in sizes.items():
        draws = [i for i in plan if items[i]["source"] == source]
        for offset in range(0, len(draws), size):
            cycle = draws[offset:offset + size]
            assert len(set(cycle)) == len(cycle)

    def rank_rows(rows, rank):
        sampler = DistributedSampler(rows, num_replicas=2, rank=rank, shuffle=False)
        return [rows[i] for i in sampler]

    resumed = mixed_indices(items, 4500 * 16, seed=42)[1500 * 16:]
    for rank in (0, 1):
        assert rank_rows(resumed, rank) == rank_rows(plan, rank)[1500 * 8:]


def test_source_schedule_rejects_incomplete_mix_and_handles_short_runs():
    items = [{"source": name} for name in ("mana", "neyshekar", "nava_yt", "caramel2_replay")]
    with pytest.raises(ValueError, match="Expected sources"):
        mixed_indices(items[:-1], 100, seed=42)
    with pytest.raises(ValueError, match="Expected sources"):
        mixed_indices(items + [{"source": "other"}], 100, seed=42)
    for total in (1, 13, 32, 101):
        assert len(mixed_indices(items, total, seed=12)) == total


def test_full_loader_requires_expanded_replay_and_shares_plan_across_ranks(tmp_path):
    import torch
    from tokenizers import Tokenizer, models
    from train.dataset import CaramelLatentDataset

    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer))
    shard = tmp_path / "shard_test.pt"
    rows = [{"source": s, "speaker": "one"} for s in ("mana", "neyshekar", "nava_yt")]
    rows += [{"source": "caramel2_replay", "speaker": "two", "id": i} for i in range(800)]
    torch.save(rows[:-1], shard)
    kwargs = dict(schedule_size=1600, require_full_mix=True, schedule_seed=7)
    with pytest.raises(ValueError, match="Incomplete"):
        CaramelLatentDataset(tmp_path, tokenizer, **kwargs)

    torch.save(rows, shard)
    rank0 = CaramelLatentDataset(tmp_path, tokenizer, seed=7, **kwargs)
    rank1 = CaramelLatentDataset(tmp_path, tokenizer, seed=8, **kwargs)
    resumed = CaramelLatentDataset(tmp_path, tokenizer, seed=8, skip_rows=320, **kwargs)
    assert rank0.full_mix and rank0.index_map == rank1.index_map
    assert resumed.index_map == rank0.index_map[320:]
    assert Counter(rows[i]["source"] for i in rank0.index_map) == {
        "mana": 640, "neyshekar": 720, "nava_yt": 160, "caramel2_replay": 80,
    }
