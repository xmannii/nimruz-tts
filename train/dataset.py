"""Latent-shard PyTorch Dataset for Caramel-2 Persian TTS fine-tuning.

Features:
- Loads compact float16 AudioVAE V2 latent shards (~11.5 MB / hr of audio).
- Builds exact Caramel-2 sequence layout:
    [optional: REF_START(103), ref_patches, REF_END(104)]
    [BOS(1), (style) text_tokens, AUDIO_START(101)]
    [target_patches...]
- On-the-fly same-speaker <p:200/500/900> pause splicing in latent space (zero audio decode).
- Stochastic mixed plain / Harakat diacritic sampling when `text_harakat` is present.
- Deterministic source quotas for the full run, with a fallback for small pilots.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from nimruz_tts.model_torch import (
    AUDIO_START_ID,
    BOS_ID,
    PAUSE_TOKENS,
    REF_AUDIO_END_ID,
    REF_AUDIO_START_ID,
)

CARAMEL_STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")
# 1 patch = 160 ms at 6.25 Hz
PAUSE_PATCH_COUNTS = {"<p:200>": 1, "<p:500>": 3, "<p:900>": 6}

# Percentages of primary training examples, before references and pause splices.
PASHMAK_MIX = {"mana": 40, "neyshekar": 45, "nava_yt": 10, "caramel2_replay": 5}


def mixed_indices(items: List[dict], total: int, seed: int) -> List[int]:
    """Make one shared schedule for all ranks. Exhaust each source before reusing clips."""
    pools = defaultdict(list)
    for idx, row in enumerate(items):
        pools[row["source"]].append(idx)
    if pools.keys() != PASHMAK_MIX.keys():
        raise ValueError(f"Expected sources {sorted(PASHMAK_MIX)}, got {sorted(pools)}")

    rng = random.Random(seed)
    schedule = []
    cumulative = 0
    draws = {}
    for source, percent in PASHMAK_MIX.items():
        cumulative += percent
        count = round(total * cumulative / 100) - len(schedule)
        schedule.extend([source] * count)
        pool = pools[source]
        order = []
        while len(order) < count:
            rng.shuffle(pool)
            order.extend(pool[:count - len(order)])
        draws[source] = iter(order)
    rng.shuffle(schedule)
    return [next(draws[source]) for source in schedule]


class CaramelTextTokenizer:
    def __init__(self, path: str | Path):
        tok = Tokenizer.from_file(str(path))
        if not hasattr(tok, "encode") and hasattr(tok, "compile"):
            tok = tok.compile()
        self._tok = tok

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                enc = self._tok.encode(chunk.strip(), add_special_tokens=False)
                ids.extend(enc.ids if hasattr(enc, "ids") else list(enc))
        return ids


def _mix_harakat(plain: str, harakat: str, rng: random.Random) -> str:
    if not harakat or harakat == plain:
        return plain
    u = rng.random()
    if u < 0.50:
        return plain
    if u < 0.85:
        return harakat
    # Partial word-level Harakat (~35% of words marked)
    pw, hw = plain.split(), harakat.split()
    if len(pw) != len(hw):
        return harakat
    return " ".join(h if rng.random() < 0.35 else p for p, h in zip(pw, hw))


def speaker_key(row: dict) -> Optional[Tuple[str, str]]:
    """Return a source-local recorder key, or None for target-only clips.

    Existing Nava shards store recording_id in speaker. Legacy Sidon labels
    can be video or shard IDs and cannot safely be used as voice identities.
    """
    source = row["source"]
    if source not in {"mana", "neyshekar", "caramel2_replay", "local"}:
        return None
    speaker = str(row.get("speaker") or "").strip()
    label = speaker.removeprefix(f"{source}:").strip().lower()
    if label in {"", "none", "null", "unknown", "unk", "nan", "-1", "local_0"}:
        return None
    if source != "mana" and label == f"{source}_spk0":
        return None
    return source, speaker


class CaramelLatentDataset(Dataset):
    """In-memory or shard-cached latent dataset (~1.15 GB RAM for 100h of audio)."""

    def __init__(
        self,
        data_dir: str | Path,
        tokenizer_path: str | Path,
        source_weights: Optional[Dict[str, int]] = None,
        ref_audio_prob: float = 0.75,
        pause_splice_prob: float = 0.15,
        max_ref_patches: int = 56,
        max_total_len: int = 512,
        seed: int = 42,
        schedule_size: Optional[int] = None,
        schedule_seed: int = 42,
        skip_rows: int = 0,
        require_full_mix: bool = False,
    ):
        self.data_dir = Path(data_dir)
        self.tokenizer = CaramelTextTokenizer(tokenizer_path)
        self.ref_audio_prob = ref_audio_prob
        self.pause_splice_prob = pause_splice_prob
        self.max_ref_patches = max_ref_patches
        self.max_total_len = max_total_len
        self.rng = random.Random(seed)

        sil_path = self.data_dir / "silence_patch.pt"
        if sil_path.exists():
            self.silence_patch = torch.load(sil_path, map_location="cpu", weights_only=True).to(torch.float16)
        else:
            self.silence_patch = torch.zeros((1, 4, 64), dtype=torch.float16)

        self.items: List[dict] = []
        self.by_speaker: Dict[Tuple[str, str], List[int]] = defaultdict(list)

        shard_files = sorted(self.data_dir.glob("shard_*.pt"))
        if not shard_files:
            raise FileNotFoundError(f"No shard_*.pt files found in {self.data_dir}")

        for sf_path in shard_files:
            rows = torch.load(sf_path, map_location="cpu", weights_only=False)
            for row in rows:
                idx = len(self.items)
                self.items.append(row)
                key = speaker_key(row)
                if key is not None:
                    self.by_speaker[key].append(idx)

        counts = Counter(row["source"] for row in self.items)
        self.full_mix = source_weights is None and counts.keys() == PASHMAK_MIX.keys()
        if require_full_mix and (not self.full_mix or counts["caramel2_replay"] < 800):
            raise ValueError(f"Incomplete or unexpected full training dataset: {dict(counts)}")
        if self.full_mix:
            # Each rank gets the same plan. Only augmentation uses the rank-specific seed.
            size = schedule_size if schedule_size is not None else len(self.items)
            self.index_map = mixed_indices(self.items, size, schedule_seed)[skip_rows:]
            return

        # Small pilots and local smoke tests can run on a subset of sources.
        weights = source_weights or {"mana": 3, "caramel2_replay": 2}
        self.index_map: List[int] = []
        for idx, item in enumerate(self.items):
            rep = max(1, int(weights.get(item["source"], 1)))
            self.index_map.extend([idx] * rep)

    def __len__(self) -> int:
        return len(self.index_map)

    def _pick_same_speaker_other(self, idx: int, spliced_idx: Optional[int] = None) -> Optional[int]:
        key = speaker_key(self.items[idx])
        if key is None:
            return None
        pool = self.by_speaker[key]
        if len(pool) <= (2 if spliced_idx is not None else 1):
            return None
        # The reference must not contain either half of the training target.
        for _ in range(5):
            cand = self.rng.choice(pool)
            if cand != idx and cand != spliced_idx:
                return cand
        return self.rng.choice([i for i in pool if i != idx and i != spliced_idx])

    def __getitem__(self, pos: int) -> Dict[str, torch.Tensor]:
        idx = self.index_map[pos]
        item = self.items[idx]
        spliced_idx = None
        style = item.get("style", "normal")
        text = _mix_harakat(item["text"], item.get("text_harakat", ""), self.rng)
        latents = item["latents"]  # (T_p, 4, 64) float16

        # Optional same-speaker <p:200/500/900> pause splicing in latent space
        if self.pause_splice_prob > 0 and self.rng.random() < self.pause_splice_prob and "<p:" not in text:
            other_idx = self._pick_same_speaker_other(idx)
            if other_idx is not None:
                other = self.items[other_idx]
                if other.get("lang", "fa") == item.get("lang", "fa"):
                    tag = self.rng.choice(tuple(PAUSE_PATCH_COUNTS.keys()))
                    n_sil = PAUSE_PATCH_COUNTS[tag]
                    other_text = _mix_harakat(other["text"], other.get("text_harakat", ""), self.rng)
                    if latents.shape[0] + n_sil + other["latents"].shape[0] <= 140:
                        text = f"{text} {tag} {other_text}"
                        sil = self.silence_patch.repeat(n_sil, 1, 1)
                        latents = torch.cat([latents, sil, other["latents"]], dim=0)
                        spliced_idx = other_idx

        # Build style-prefixed text tokens + AUDIO_START_ID
        style_desc = CARAMEL_STYLES.get(style, "")
        prompt_text = f"({style_desc}){text}" if style_desc else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]

        # Optional reference speaker audio prefix [103, ref_patches, 104] (loss_mask = 0)
        ref_patches = None
        if self.ref_audio_prob > 0 and self.rng.random() < self.ref_audio_prob:
            ref_idx = self._pick_same_speaker_other(idx, spliced_idx)
            if ref_idx is not None:
                rp = self.items[ref_idx]["latents"]
                if rp.shape[0] > self.max_ref_patches:
                    start = self.rng.randint(0, rp.shape[0] - self.max_ref_patches)
                    rp = rp[start : start + self.max_ref_patches]
                ref_patches = rp

        # Assemble unified sequence tensors
        n_tgt = latents.shape[0]
        n_txt = len(text_ids)
        n_ref = (ref_patches.shape[0] + 2) if ref_patches is not None else 0
        total_len = n_ref + n_txt + n_tgt

        # If too long, drop ref prefix first
        if total_len > self.max_total_len and ref_patches is not None:
            ref_patches = None
            n_ref = 0
            total_len = n_txt + n_tgt

        tokens = torch.zeros(total_len, dtype=torch.long)
        text_mask = torch.zeros(total_len, dtype=torch.float32)
        audio_mask = torch.zeros(total_len, dtype=torch.float32)
        loss_mask = torch.zeros(total_len, dtype=torch.float32)
        stop_labels = torch.zeros(total_len, dtype=torch.long)
        audio_feats = torch.zeros((total_len, 4, 64), dtype=torch.float16)

        cur = 0
        if ref_patches is not None:
            rlen = ref_patches.shape[0]
            tokens[cur] = REF_AUDIO_START_ID
            text_mask[cur] = 1.0
            cur += 1
            audio_feats[cur : cur + rlen] = ref_patches
            audio_mask[cur : cur + rlen] = 1.0
            cur += rlen
            tokens[cur] = REF_AUDIO_END_ID
            text_mask[cur] = 1.0
            cur += 1

        tokens[cur : cur + n_txt] = torch.tensor(text_ids, dtype=torch.long)
        text_mask[cur : cur + n_txt] = 1.0
        cur += n_txt

        audio_feats[cur : cur + n_tgt] = latents
        audio_mask[cur : cur + n_tgt] = 1.0
        loss_mask[cur : cur + n_tgt] = 1.0
        stop_labels[cur + n_tgt - 1] = 1

        return {
            "text_tokens": tokens,
            "text_mask": text_mask,
            "audio_feats": audio_feats,
            "audio_mask": audio_mask,
            "loss_mask": loss_mask,
            "stop_labels": stop_labels,
        }


def collate_caramel_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_t = max(b["text_tokens"].shape[0] for b in batch)
    B = len(batch)
    text_tokens = torch.zeros((B, max_t), dtype=torch.long)
    text_mask = torch.zeros((B, max_t), dtype=torch.float32)
    audio_feats = torch.zeros((B, max_t, 4, 64), dtype=torch.float16)
    audio_mask = torch.zeros((B, max_t), dtype=torch.float32)
    loss_mask = torch.zeros((B, max_t), dtype=torch.float32)
    stop_labels = torch.zeros((B, max_t), dtype=torch.long)

    for i, b in enumerate(batch):
        t = b["text_tokens"].shape[0]
        text_tokens[i, :t] = b["text_tokens"]
        text_mask[i, :t] = b["text_mask"]
        audio_feats[i, :t] = b["audio_feats"]
        audio_mask[i, :t] = b["audio_mask"]
        loss_mask[i, :t] = b["loss_mask"]
        stop_labels[i, :t] = b["stop_labels"]

    return {
        "text_tokens": text_tokens,
        "text_mask": text_mask,
        "audio_feats": audio_feats,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "stop_labels": stop_labels,
    }
