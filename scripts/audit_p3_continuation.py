"""Reconstruct main-v1 continuation draws with manifest lengths, no downloads or training.

Run with the same metadata directory as scripts/audit_p3_labels.py. The in-memory
stand-ins have no speech signal. Use this for sampling statistics only.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import statistics
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_p3_labels import digest, PHONE_SHA, POOL, read
from train.dataset import CaramelLatentDataset, coverage_schedule


def sentence_end(phones):
    return bool(re.search(r'[.؟!?…][»”"\]\)\s]*$', phones))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p31", action="store_true", help="Rehearse the 4090 recipe using only local metadata")
    parser.add_argument("--pairs", type=Path, help="Rehearse Phase 2 with a private reviewed list")
    args = parser.parse_args()
    if args.pairs and not args.p31:
        parser.error("--pairs requires --p31")
    torch.set_num_threads(1)
    out = ROOT / "outputs/stability_review"
    meta = out / "metadata"
    base = ROOT / "outputs/mana09/hub_base"
    labels = meta / "phonemes_pashmak3_g2pv3_v2.jsonl"
    if digest(labels) != PHONE_SHA:
        raise ValueError("Expected e3615599 labels")
    shards = defaultdict(list)
    zero = torch.zeros((1, 4, 64), dtype=torch.float16)
    for source in (*POOL, "replay"):
        path = meta / f"manifest_{source}.jsonl"
        for row in read(path if path.exists() else base / path.name):
            row["latents"] = zero.expand(int(row["n_patches"]), 4, 64)
            shards[row["shard"]].append(row)
    if len(shards) != 308:
        raise ValueError(f"Unexpected shard count {len(shards)}")
    for rows in shards.values():
        rows.sort(key=lambda r: r["idx"])
    orig_glob = Path.glob
    def manifest_glob(path, pattern):
        if path == meta and pattern == "shard_*.pt":
            return iter(path / name for name in shards)
        return orig_glob(path, pattern)
    def load_meta(path, **kwargs):
        return shards[Path(path).name]
    if args.p31:
        from scripts.pashmak31_4090 import HASHES, STAGES
        for name, expected in HASHES.items():
            if digest(meta / name) != expected:
                raise ValueError(f"Wrong sidecar {name}")
        stage = STAGES[2 if args.pairs else 1]
        size, prob, sources = stage["saves"][-1] * 16, float(stage["history"]), ["mana", "yodas2_sidon", "nava_yt"]
    else:
        size, prob, sources = 160000, 0.80, ["mana"]
    with patch.object(Path, "glob", manifest_glob), patch.object(torch, "load", load_meta):
        ds = CaramelLatentDataset(
            meta, ROOT / "weights/caramel-2/tokenizer.json", max_total_len=640, seed=42,
            schedule_size=size, schedule_seed=42, text_mode="phoneme", phoneme_map_path=labels,
            validation_per_source=32, coverage=True, min_hnr=0.70, max_speaker_share=0.30,
            continuation_prob=prob, max_prev_patches=64, continuation_sources=sources,
            verified_pairs=args.pairs, require_full_mix=args.p31,
            allowlist_path=meta / "allowlist_neyshekar_v1.jsonl",
            frozen_val_path=meta / "validation_frozen.jsonl")
    if args.p31:
        print(f"Training {len(ds.items)}, validation {len(ds.validation_samples)}, {ds.allowlist_stats}", flush=True)
        if (len(ds.items), len(ds.validation_samples), ds.allowlist_stats["admitted_clips"]) != (113216, 96, 11478):
            raise ValueError("Training split mismatch")
        longest = 0
        for pos in range(len(ds)):
            sample = ds[pos]
            longest = max(longest, len(sample["stop_labels"]))
            if sample["stop_labels"][-1] != 1 or sample["stop_labels"].sum() != 1:
                raise ValueError(f"Invalid stop label at {pos}")
        stats = ds.runtime_stats
        counts = Counter(ds.items[i]["source"] for i in ds.index_map)
        if (counts["caramel2_replay"] != size // 20 or stats["cont_with_ref"] != round(size * prob)
                or stats["cont_no_ref"] or stats["hist_dropped_budget"] or stats["ref_dropped_budget"]
                or longest > 640):
            raise ValueError(f"Invalid schedule {counts} {stats} {longest=}")
        print(json.dumps(dict(draws=counts, counters=stats, max_length=longest,
                              pairs=ds.pair_stats() if args.pairs else None), indent=2))
        return
    def flags(prev, cur):
        a = sentence_end(ds._resolve_text(prev))
        b = sentence_end(ds._resolve_text(cur))
        return dict(total=1, prev_terminal=int(a), both_terminal=int(a and b),
                    prev_six_seconds=int(prev["dur"] >= 6),
                    prev_six_and_terminal=int(a and prev["dur"] >= 6),
                    both_terminal_six_seconds_each=int(a and b and min(prev["dur"], cur["dur"]) >= 6))
    eligible, used, targets = Counter(), Counter(), Counter()
    for cur, prev in ds.adjacent_prev.items():
        eligible.update(flags(ds.items[prev], ds.items[cur]))
    print("Eligible", eligible, flush=True)
    durations = []
    for pos, cur in enumerate(ds.index_map):
        targets[ds.items[cur]["source"]] += 1
        before = ds.runtime_stats["cont_src_mana"]
        ds[pos]
        if ds.runtime_stats["cont_src_mana"] != before:
            prev = ds.items[ds.adjacent_prev[cur]]
            used.update(flags(prev, ds.items[cur]))
            durations.append(prev["dur"])
    saved = json.loads((ROOT / "outputs/ckpts_p3_main/pashmak3_main_v1/ckpt_step_010000.json").read_text())
    stats = saved["dataset_runtime_stats_all_ranks"]
    mismatches = {k: (v, ds.runtime_stats.get(k)) for k, v in stats.items() if ds.runtime_stats.get(k) != v}
    if mismatches or eligible["total"] != 24389 or targets["mana"] != 45696:
        raise RuntimeError(f"Cannot reproduce main-v1 sampling. {mismatches=} {eligible=} {targets=}")
    report = dict(eligible=eligible, drawn=used, targets=targets, counters=stats,
                  median_previous_seconds=statistics.median(durations))
    print(json.dumps(report, indent=2))
    (out / "history_profile.json").write_text(json.dumps(report, indent=2)+"\n")

    # Same primary draw schedule, with rolling history removed. Reference selection,
    # random pause splices and all length checks still go through the real loader.
    ds.continuation_prob = 0.0
    ds.rng = random.Random(42)
    ds.index_map = coverage_schedule(ds.items, 6500 * 16, 42, max_speaker_share=0.30)
    for k in ds.runtime_stats:
        ds.runtime_stats[k] = 0
    seen, seen_fa, targets = set(), set(), Counter()
    rehearsal = {}
    max_len = 0
    for pos, cur in enumerate(ds.index_map):
        source = ds.items[cur]["source"]
        seen.add(cur)
        if source != "caramel2_replay":
            seen_fa.add(cur)
        targets[source] += 1
        sample = ds[pos]
        max_len = max(max_len, len(sample["text_tokens"]))
        if sample["stop_labels"][-1].item() != 1 or sample["stop_labels"].sum().item() != 1:
            raise RuntimeError(f"Bad stop label at draw {pos}")
        if pos + 1 in (4000, 8000, 16000, 32000, 64000, 104000):
            rehearsal[(pos + 1) // 16] = dict(unique=len(seen), unique_fa=len(seen_fa),
                                              targets=dict(targets), counters=dict(ds.runtime_stats),
                                              max_length=max_len)
    print("Proposed 6500", rehearsal[6500])
    (out / "stateless_rehearsal.json").write_text(json.dumps(rehearsal, indent=2)+"\n")


if __name__ == "__main__":
    main()
