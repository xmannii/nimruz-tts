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
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from nimruz_tts.model_torch import (
    AUDIO_START_ID,
    BOS_ID,
    PAUSE_TOKENS,
    REF_AUDIO_END_ID,
    REF_AUDIO_START_ID,
    SPECIAL_TOKENS,
)
from nimruz_tts.pashmak3 import (
    compute_corpus_prosody_stats,
    extract_training_style_vector,
    format_hybrid_text,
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
SPECIAL_RE = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")
# 1 patch = 160 ms at 6.25 Hz
PAUSE_PATCH_COUNTS = {"<p:200>": 1, "<p:500>": 3, "<p:900>": 6}

# Percentages of primary training examples, before references and pause splices.
PASHMAK_MIX = {"mana": 40, "neyshekar": 45, "nava_yt": 10, "caramel2_replay": 5}

# Only studio-clean sources may carry non-normal style tags or <p:...> pause splices.
# Crowd-sourced / YouTube sources (cv22_sidon, yodas2_sidon, nava_yt) stay "normal" and never pause-splice
# so noisy clip boundaries and punctuation-based heuristic tags cannot pollute emotions or <p:500> pauses.
STYLE_TRUSTED_SOURCES = {"caramel2_replay", "local", "mana", "neyshekar", "podcast_studio", "podcast_studio_p2"}
PAUSE_SPLICE_SOURCES = {"caramel2_replay", "local", "mana", "neyshekar", "podcast_studio", "podcast_studio_p2"}
STUDIO_CLEAN_HNR = 0.75


def resolve_clean_style(item: dict) -> str:
    """Return a clean style label, forcing 'normal' on web/crowd sources, allowlist rows, or low-HNR Persian clips."""
    if item.get("_allowlist_target_only"):
        return "normal"
    style = str(item.get("style") or "normal")
    if style == "normal":
        return "normal"
    source = str(item.get("source") or "")
    if source in {"caramel2_replay", "local"}:
        return style
    if source not in STYLE_TRUSTED_SOURCES:
        return "normal"
    hnr = item.get("hnr")
    if hnr is not None and float(hnr) < STUDIO_CLEAN_HNR:
        return "normal"
    return style


def can_pause_splice(item: dict) -> bool:
    """Allow synthetic <p:200/500/900> splicing only on studio-clean clips (never noisy crowd/YT edges or allowlist rows)."""
    if item.get("_allowlist_target_only"):
        return False
    source = str(item.get("source") or "")
    if source in {"caramel2_replay", "local"}:
        return True
    if source not in PAUSE_SPLICE_SOURCES:
        return False
    hnr = item.get("hnr")
    if hnr is not None and float(hnr) < STUDIO_CLEAN_HNR:
        return False
    return True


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
        for chunk in SPECIAL_RE.split(text):
            if chunk in SPECIAL_TOKENS:
                ids.append(SPECIAL_TOKENS[chunk])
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


_MANA_ID_RE = re.compile(r"^mana:(\d+)-(\d+)\.wav$")
_NAVA_ID_RE = re.compile(r"^nava_yt:([0-9a-f]+)-(\d+)-(\d+)$")
_YODAS_UTT_RE = re.compile(r":(\d+)$")


def _meta_field(row: dict, key: str):
    """Read metadata from top-level row or nested `row['provenance']`, preserving valid 0.0 values."""
    val = row.get(key)
    if val is not None:
        return val
    prov = row.get("provenance")
    if isinstance(prov, dict):
        return prov.get(key)
    return None


def recording_group_id(row: dict) -> str:
    """Return a canonical recording/document identifier to prevent ref leakage & group segments."""
    raw_rec = _meta_field(row, "recording_id")
    explicit = str(raw_rec).strip() if raw_rec is not None else ""
    if explicit:
        return explicit
    cid = str(row.get("id") or "")
    m_mana = _MANA_ID_RE.match(cid)
    if m_mana:
        return f"mana:{m_mana.group(1)}"
    m_nava = _NAVA_ID_RE.match(cid)
    if m_nava:
        return f"nava_yt:{m_nava.group(1)}"
    return ""


def _item_n_patches(row: dict) -> int:
    lat = row.get("latents")
    if lat is not None and hasattr(lat, "shape"):
        return int(lat.shape[0])
    return int(row.get("n_patches") or 0)


def build_verified_adjacent_prev(
    items: List[dict],
    *,
    max_gap_sec: float = 2.5,
    max_prev_patches: int = 64,
    max_pair_patches: int = 170,
    nava_sample_rate: float = 16000.0,
    allowed_sources: Optional[Sequence[str]] = None,
) -> Tuple[Dict[int, int], Dict[str, int]]:
    """Build deterministic `cur_idx -> prev_idx` map for verified consecutive same-recording clips.

    Strictly verifies segment order and (where available) timestamp gaps across both flat manifest
    rows and nested `row["provenance"]` shard layouts (preserving valid 0.0 timestamps):
    - `mana`: same document (`mana:<doc>-<seg>.wav`) with `seg_cur == seg_prev + 1`.
    - `yodas2_sidon`: same `recording_id`, `utt_cur == utt_prev + 1`, and `-0.2 <= gap <= max_gap_sec`.
    - `nava_yt`: same video hash (`nava_yt:<hash>-<start>-<end>`) with `-0.2 <= gap <= max_gap_sec`.
    Never pairs shuffled sources (`neyshekar`, `cv22_sidon`, `caramel2_replay`).
    When `allowed_sources` is non-empty, restricts ONLY continuation pairs to those sources.
    """
    allowed = {s.strip() for s in allowed_sources if s and s.strip()} if allowed_sources else None
    mana_docs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    yodas_recs: Dict[str, List[Tuple[float, float, int, int]]] = defaultdict(list)
    nava_vids: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    podcast_recs: Dict[str, List[Tuple[int, float, float, str, int]]] = defaultdict(list)

    for idx, row in enumerate(items):
        if row.get("_allowlist_target_only"):
            continue
        src = str(row.get("source") or "")
        if allowed is not None and src not in allowed:
            continue
        cid = str(row.get("id") or "")
        if src == "mana":
            m = _MANA_ID_RE.match(cid)
            if m:
                mana_docs[int(m.group(1))].append((int(m.group(2)), idx))
        elif src in {"podcast_studio", "podcast_studio_p2"}:
            raw_rec = _meta_field(row, "recording_id")
            rec = str(raw_rec).strip() if raw_rec is not None else ""
            cidx = _meta_field(row, "clip_index")
            start_sec = _meta_field(row, "start_sec")
            end_sec = _meta_field(row, "end_sec")
            spk = str(row.get("speaker") or "").strip()
            if rec and cidx is not None and start_sec is not None and end_sec is not None:
                podcast_recs[rec].append((int(cidx), float(start_sec), float(end_sec), spk, idx))
        elif src == "yodas2_sidon":
            raw_rec = _meta_field(row, "recording_id")
            rec = str(raw_rec).strip() if raw_rec is not None else ""
            start_sec = _meta_field(row, "start_sec")
            end_sec = _meta_field(row, "end_sec")
            m = _YODAS_UTT_RE.search(cid)
            if rec and m and start_sec is not None and end_sec is not None:
                yodas_recs[rec].append((float(start_sec), float(end_sec), int(m.group(1)), idx))
        elif src == "nava_yt":
            m = _NAVA_ID_RE.match(cid)
            if m:
                nava_vids[m.group(1)].append((int(m.group(2)), int(m.group(3)), idx))

    adj: Dict[int, int] = {}
    by_source: Counter = Counter()

    def _try_link(prev_i: int, cur_i: int) -> None:
        p_row, c_row = items[prev_i], items[cur_i]
        if p_row.get("lang", "fa") != c_row.get("lang", "fa"):
            return
        np_prev = _item_n_patches(p_row)
        np_cur = _item_n_patches(c_row)
        if np_prev <= 0 or np_prev > max_prev_patches or (np_prev + np_cur) > max_pair_patches:
            return
        adj[cur_i] = prev_i
        by_source[str(c_row.get("source") or "unknown")] += 1

    for entries in mana_docs.values():
        entries.sort(key=lambda x: x[0])
        for (s1, i1), (s2, i2) in zip(entries, entries[1:]):
            if s2 == s1 + 1:
                _try_link(i1, i2)

    for entries in yodas_recs.values():
        entries.sort(key=lambda x: (x[0], x[2]))
        for (_st1, en1, u1, i1), (st2, _en2, u2, i2) in zip(entries, entries[1:]):
            if u2 != u1 + 1:
                continue
            gap = st2 - en1
            if -0.2 <= gap <= max_gap_sec:
                _try_link(i1, i2)

    for entries in nava_vids.values():
        entries.sort(key=lambda x: x[0])
        for (_s1, e1, i1), (s2, _e2, i2) in zip(entries, entries[1:]):
            gap = (s2 - e1) / nava_sample_rate
            if -0.2 <= gap <= max_gap_sec:
                _try_link(i1, i2)

    for entries in podcast_recs.values():
        entries.sort(key=lambda x: (x[0], x[1]))
        for (c1, _st1, en1, spk1, i1), (c2, st2, _en2, spk2, i2) in zip(entries, entries[1:]):
            if c2 != c1 + 1 or (spk1 and spk2 and spk1 != spk2):
                continue
            gap = st2 - en1
            if -0.2 <= gap <= max_gap_sec:
                _try_link(i1, i2)

    return adj, dict(by_source)


def speaker_key(row: dict) -> Optional[Tuple[str, str]]:
    """Return a source-local recorder key, or None for target-only clips.

    Existing Nava shards store recording_id in speaker. Legacy Sidon labels
    can be video or shard IDs and cannot safely be used as voice identities.
    Allowlisted recovered rows stay strictly target-only.
    """
    if row.get("_allowlist_target_only"):
        return None
    source = row["source"]
    if source not in {"mana", "neyshekar", "cv22_sidon", "caramel2_replay", "local", "podcast_studio", "podcast_studio_p2"}:
        return None
    speaker = str(row.get("speaker") or "").strip()
    label = speaker.removeprefix(f"{source}:").strip().lower()
    if label in {"", "none", "null", "unknown", "unk", "nan", "-1", "local_0"}:
        return None
    if source != "mana" and label == f"{source}_spk0":
        return None
    if source == "cv22_sidon" and not (len(label) >= 32 and all(c in "0123456789abcdef" for c in label)):
        return None
    return source, speaker


def _balance_speaker_key(row: dict, idx: int) -> str:
    """Group clips by real speaker identity for post-cap balancing (including allowlisted targets)."""
    source = str(row.get("source") or "")
    if source in {"mana", "neyshekar", "cv22_sidon", "caramel2_replay", "local", "podcast_studio", "podcast_studio_p2"}:
        speaker = str(row.get("speaker") or "").strip()
        label = speaker.removeprefix(f"{source}:").strip().lower()
        valid = label not in {"", "none", "null", "unknown", "unk", "nan", "-1", "local_0"}
        if valid and (source == "mana" or label != f"{source}_spk0"):
            if source != "cv22_sidon" or (len(label) >= 32 and all(c in "0123456789abcdef" for c in label)):
                return f"{source}:{speaker}"
    return f"__solo_{idx}"


def coverage_schedule(items, total, seed, max_speaker_share: float = 0.0):
    """Shuffle Persian clips once per pass (optionally capping single-speaker post-cap share). Interleave 5% English replay."""
    rng = random.Random(seed)
    fa, en = [], []
    for idx, row in enumerate(items):
        (en if row["source"] == "caramel2_replay" else fa).append(idx)
    if not fa or not en:
        raise ValueError("Coverage sampler needs both Persian and English clips")

    def cycle(pool):
        while True:
            rng.shuffle(pool)
            yield from pool

    primary = None
    if 0.0 < max_speaker_share < 1.0:
        by_spk: Dict[str, List[int]] = defaultdict(list)
        for idx in fa:
            by_spk[_balance_speaker_key(items[idx], idx)].append(idx)
        # Solve exact post-cap fixed point: cap / (uncapped_sum + d * cap) <= max_speaker_share
        spk_lists = sorted(by_spk.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        capped: Dict[str, List[int]] = {}
        uncapped_sum = len(fa)
        for spk, ids in spk_lists:
            d = len(capped)
            denom = 1.0 - d * max_speaker_share
            if denom <= 1e-9:
                break
            thresh = max_speaker_share * uncapped_sum / denom
            if len(ids) > thresh:
                capped[spk] = list(ids)
                uncapped_sum -= len(ids)
            else:
                break
        if capped:
            d = len(capped)
            if d * max_speaker_share < 1.0 - 1e-9 and uncapped_sum > 0:
                cap = max(1, int(math.floor(max_speaker_share * uncapped_sum / (1.0 - d * max_speaker_share))))
            else:
                cap = max(1, min(len(ids) for _, ids in spk_lists))
            uncapped_pool = [idx for spk, ids in spk_lists if spk not in capped for idx in ids]
            # Rotate through each capped speaker's full clip pool across passes so no clips are wasted.
            capped_cursors = []
            for spk in sorted(capped):
                pool = list(capped[spk])
                rng.shuffle(pool)
                capped_cursors.append((pool, 0))

            def primary_gen():
                while True:
                    pass_pool = list(uncapped_pool)
                    for ci, (pool, pos) in enumerate(capped_cursors):
                        taken = []
                        while len(taken) < cap:
                            if pos >= len(pool):
                                rng.shuffle(pool)
                                pos = 0
                            chunk = pool[pos : pos + (cap - len(taken))]
                            taken.extend(chunk)
                            pos += len(chunk)
                        capped_cursors[ci] = (pool, pos)
                        pass_pool.extend(taken)
                    rng.shuffle(pass_pool)
                    yield from pass_pool

            primary = primary_gen()

    if primary is None:
        primary = cycle(fa)
    replay = cycle(en)
    schedule = []
    # Each block has a random replay slot so both DDP ranks see English.
    for _ in range(0, total, 20):
        slot = rng.randrange(20)
        schedule.extend(next(replay if j == slot else primary) for j in range(20))
    return schedule[:total]


def validation_indices(items, count, seed):
    """Choose the same validation clips on both ranks, excluding duplicate transcripts.

    Only sources actually present in `items` are sampled (so excluding a source such
    as `nava_yt` does not fail with 'Insufficient distinct validation examples').
    """
    rng = random.Random(seed)
    selected, texts = [], set()
    present = {r.get("source") for r in items if r.get("source") and r.get("source") != "caramel2_replay"}
    preferred = ["mana", "neyshekar", "podcast_studio_p2", "podcast_studio", "cv22_sidon", "local"]
    ordered_sources = [s for s in preferred if s in present] + sorted(present - set(preferred))
    for src in ordered_sources:
        pool = [i for i, r in enumerate(items) if r["source"] == src]
        rng.shuffle(pool)
        src_texts: set[str] = set()
        added = 0
        for idx in pool:
            text = str(items[idx].get("text") or "").strip()
            if text and text not in texts and text not in src_texts:
                selected.append(idx)
                texts.add(text)
                src_texts.add(text)
                added += 1
                if added == count:
                    break
        if added == 0:
            continue
    return selected, texts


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
        text_mode: str = "persian",
        phoneme_map_path: Optional[str | Path] = None,
        validation_per_source: int = 0,
        coverage: bool = False,
        min_hnr: float = 0.0,
        exclude_sources: Optional[Iterable[str]] = None,
        max_speaker_share: float = 0.0,
        continuation_prob: float = 0.0,
        max_prev_patches: int = 64,
        verified_adjacent_only: bool = True,
        max_adjacent_gap_sec: float = 2.5,
        continuation_sources: Optional[Sequence[str]] = None,
        allowlist_path: Optional[str | Path] = None,
        frozen_val_path: Optional[str | Path] = None,
        phoneme_drop_prob: float = 0.0,
        include_style_vec: bool = False,
        verified_pairs: Optional[str | Path] = None,
    ):
        if text_mode not in ("persian", "phoneme", "hybrid"):
            raise ValueError(f"Unsupported text_mode={text_mode!r}; expected 'persian', 'phoneme', or 'hybrid'.")
        if allowlist_path is not None and frozen_val_path is None:
            raise ValueError("--allowlist requires --frozen-val so the original held-out validation texts stay strictly fixed.")
        self.data_dir = Path(data_dir)
        self.tokenizer = CaramelTextTokenizer(tokenizer_path)
        self.ref_audio_prob = ref_audio_prob
        self.pause_splice_prob = pause_splice_prob
        self.max_ref_patches = max_ref_patches
        self.max_total_len = max_total_len
        self.text_mode = text_mode
        self.continuation_prob = float(continuation_prob)
        self.max_prev_patches = int(max_prev_patches)
        self.verified_adjacent_only = bool(verified_adjacent_only)
        self.max_adjacent_gap_sec = float(max_adjacent_gap_sec)
        self.continuation_sources = sorted({s.strip() for s in (continuation_sources or ()) if s and s.strip()})
        self.phoneme_drop_prob = float(phoneme_drop_prob)
        self.include_style_vec = bool(include_style_vec)
        self.corpus_prosody_stats: Optional[Dict[str, Tuple[float, float]]] = None
        self.adjacent_prev: Dict[int, int] = {}
        self.verified_plan = {}
        self.pair_draws = Counter()
        self.adjacent_counts_by_source: Dict[str, int] = {}
        self.allowlist_stats: Dict[str, Any] = {
            "enabled": bool(allowlist_path is not None),
            "frozen_val_clips": 0,
            "approved_entries": 0,
            "admitted_clips": 0,
            "admitted_hours": 0.0,
            "val_overlap_blocked": 0,
            "controls_ignored": 0,
            "unapproved_ignored": 0,
        }
        frozen_val_ids: Dict[str, str] = {}
        frozen_val_hashes: set[str] = set()
        if frozen_val_path is not None:
            with Path(frozen_val_path).open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        cid, th = str(rec["id"]), str(rec["text_hash"])
                        frozen_val_ids[cid] = th
                        frozen_val_hashes.add(th)
            self.allowlist_stats["frozen_val_clips"] = len(frozen_val_ids)
        allowlist_approved: Dict[str, str] = {}
        if allowlist_path is not None:
            with Path(allowlist_path).open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("control"):
                        self.allowlist_stats["controls_ignored"] += 1
                        continue
                    if rec.get("approved") is not True:
                        self.allowlist_stats["unapproved_ignored"] += 1
                        continue
                    allowlist_approved[str(rec["id"])] = str(rec["text_hash"])
            self.allowlist_stats["approved_entries"] = len(allowlist_approved)
        self.runtime_stats: Dict[str, int] = {
            "total_items": 0,
            "cont_with_ref": 0,
            "cont_no_ref": 0,
            "cont_src_mana": 0,
            "cont_src_podcast_studio": 0,
            "cont_src_podcast_studio_p2": 0,
            "cont_src_yodas2_sidon": 0,
            "cont_src_nava_yt": 0,
            "cont_src_other": 0,
            "ref_dropped_budget": 0,
            "hist_dropped_budget": 0,
            "single_with_ref": 0,
            "single_no_ref": 0,
        }
        self.rng = random.Random(seed)
        self.phoneme_map: Dict[str, str] = {}
        hashes = {}
        excluded = set()
        if self.text_mode in ("phoneme", "hybrid"):
            pm_path = Path(phoneme_map_path) if phoneme_map_path is not None else (self.data_dir / "phonemes_negara_v71_r4.jsonl")
            if not pm_path.exists():
                raise FileNotFoundError(
                    f"text_mode={self.text_mode!r} requires phoneme sidecar JSONL at {pm_path}. "
                    "Generate it with `python -m data.phonemize_manifests --data-dir <dir>`."
                )
            with pm_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        if rec["id"] in excluded or rec["id"] in self.phoneme_map:
                            raise ValueError(f"Duplicate phoneme label: {rec['id']}")
                        if rec.get("exclude"):
                            excluded.add(rec["id"])
                            hashes[rec["id"]] = rec["text_hash"]
                            continue
                        if not rec["text_phoneme"].strip():
                            raise ValueError(f"Duplicate or empty phoneme label: {rec['id']}")
                        self.phoneme_map[rec["id"]] = rec["text_phoneme"]
                        if "text_hash" in rec:
                            hashes[rec["id"]] = rec["text_hash"]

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

        excluded_sources = {s.strip() for s in (exclude_sources or ()) if s and s.strip()}
        admitted_sec = 0.0
        for sf_path in shard_files:
            rows = torch.load(sf_path, map_location="cpu", weights_only=False)
            for row in rows:
                is_frozen_val = bool(frozen_val_ids) and row.get("id") in frozen_val_ids
                if excluded_sources and row.get("source") in excluded_sources and not is_frozen_val:
                    continue
                if excluded and row["id"] in excluded:
                    from data.phonemize_manifests import fingerprint
                    if row.get("lang") == "en" or hashes[row["id"]] != fingerprint(row["text"].strip()):
                        raise ValueError(f"Invalid exclusion for {row['id']}")
                    continue
                if (
                    min_hnr > 0.0
                    and not is_frozen_val
                    and row.get("source") not in ("caramel2_replay", "podcast_studio", "podcast_studio_p2")
                    and row.get("lang", "fa") != "en"
                ):
                    if float(row.get("hnr", 1.0)) < min_hnr:
                        if allowlist_approved and row.get("id") in allowlist_approved:
                            from data.phonemize_manifests import fingerprint
                            th = fingerprint(row["text"].strip())
                            if th != allowlist_approved[row["id"]]:
                                raise ValueError(f"Stale allowlist text_hash for {row['id']}")
                            if th in frozen_val_hashes:
                                self.allowlist_stats["val_overlap_blocked"] += 1
                                continue
                            row = dict(row)
                            row["_allowlist_target_only"] = True
                            self.allowlist_stats["admitted_clips"] += 1
                            admitted_sec += float(row.get("dur", 0.0))
                        else:
                            continue
                idx = len(self.items)
                self.items.append(row)
                key = speaker_key(row)
                if key is not None:
                    self.by_speaker[key].append(idx)
        self.allowlist_stats["admitted_hours"] = round(admitted_sec / 3600.0, 4)

        counts = Counter(row["source"] for row in self.items)
        if self.text_mode in ("phoneme", "hybrid"):
            fa_items = [r for r in self.items if r.get("source") != "caramel2_replay" and r.get("lang", "fa") != "en"]
            if fa_items:
                covered = sum(1 for r in fa_items if r["id"] in self.phoneme_map)
                from data.phonemize_manifests import fingerprint
                for row in fa_items:
                    if row["id"] in hashes and hashes[row["id"]] != fingerprint(row["text"].strip()):
                        raise ValueError(f"Stale phoneme label for {row['id']}")
                if covered != len(fa_items):
                    raise ValueError(
                        f"Incomplete phoneme sidecar coverage: {covered}/{len(fa_items)} ({covered / len(fa_items):.1%}) Persian clips matched."
                    )
        if self.include_style_vec:
            self.corpus_prosody_stats = compute_corpus_prosody_stats(self.items)
        self.validation_samples = []
        if frozen_val_ids:
            from data.phonemize_manifests import fingerprint
            id_to_idx = {r["id"]: i for i, r in enumerate(self.items)}
            missing_val = [cid for cid in frozen_val_ids if cid not in id_to_idx]
            if missing_val:
                raise ValueError(f"Missing {len(missing_val)} frozen validation clips (first: {missing_val[0]})")
            selected = []
            held_text = set()
            for cid, expected_hash in frozen_val_ids.items():
                vi = id_to_idx[cid]
                vtxt = self.items[vi]["text"].strip()
                if fingerprint(vtxt) != expected_hash:
                    raise ValueError(f"Frozen validation text_hash mismatch for {cid}")
                selected.append(vi)
                held_text.add(vtxt)
            self.index_map = selected
            self.ref_audio_prob = self.pause_splice_prob = 0.0
            self.continuation_prob = self.phoneme_drop_prob = 0.0
            self.validation_samples = [self[i] for i in range(len(selected))]
            for k in self.runtime_stats:
                self.runtime_stats[k] = 0
            self.ref_audio_prob, self.pause_splice_prob = ref_audio_prob, pause_splice_prob
            self.continuation_prob, self.phoneme_drop_prob = float(continuation_prob), float(phoneme_drop_prob)
            self.items = [
                r for r in self.items
                if r["id"] not in frozen_val_ids
                and r["text"].strip() not in held_text
                and fingerprint(r["text"].strip()) not in frozen_val_hashes
            ]
            self.by_speaker.clear()
            for idx, row in enumerate(self.items):
                key = speaker_key(row)
                if key is not None:
                    self.by_speaker[key].append(idx)
            counts = Counter(r["source"] for r in self.items)
        elif validation_per_source:
            selected, held_text = validation_indices(self.items, validation_per_source, schedule_seed)
            self.index_map = selected
            self.ref_audio_prob = self.pause_splice_prob = 0.0
            self.continuation_prob = self.phoneme_drop_prob = 0.0
            self.validation_samples = [self[i] for i in range(len(selected))]
            for k in self.runtime_stats:
                self.runtime_stats[k] = 0
            self.ref_audio_prob, self.pause_splice_prob = ref_audio_prob, pause_splice_prob
            self.continuation_prob, self.phoneme_drop_prob = float(continuation_prob), float(phoneme_drop_prob)
            self.items = [r for r in self.items if r["text"].strip() not in held_text]
            self.by_speaker.clear()
            for idx, row in enumerate(self.items):
                key = speaker_key(row)
                if key is not None:
                    self.by_speaker[key].append(idx)
            counts = Counter(r["source"] for r in self.items)

        # Build verified adjacent continuation index strictly on remaining training items (zero val leakage)
        self.adjacent_prev, self.adjacent_counts_by_source = build_verified_adjacent_prev(
            self.items,
            max_gap_sec=self.max_adjacent_gap_sec,
            max_prev_patches=self.max_prev_patches,
            max_pair_patches=170,
            allowed_sources=self.continuation_sources or None,
        )

        has_core_sources = PASHMAK_MIX.keys() <= counts.keys()
        if coverage and source_weights is None and "caramel2_replay" in counts and len(counts) >= 2:
            self.full_mix = True
        else:
            self.full_mix = source_weights is None and counts.keys() == PASHMAK_MIX.keys()
        if require_full_mix and (not has_core_sources or counts["caramel2_replay"] < 800):
            raise ValueError(f"Incomplete or unexpected full training dataset: {dict(counts)}")
        if verified_pairs and (not self.full_mix or not coverage or skip_rows or not verified_adjacent_only
                               or text_mode != "phoneme" or not self.validation_samples):
            raise ValueError("Verified pairs require fresh phoneme coverage, strict adjacency and a held-out split")
        if self.full_mix:
            # Each rank gets the same plan. Only augmentation uses the rank-specific seed.
            size = schedule_size if schedule_size is not None else len(self.items)
            if coverage:
                self.index_map = coverage_schedule(
                    self.items, size, schedule_seed, max_speaker_share=max_speaker_share
                )[skip_rows:]
            else:
                self.index_map = mixed_indices(self.items, size, schedule_seed)[skip_rows:]
            if verified_pairs is not None:
                from train.verified_pairs import plan_verified_pairs
                self.verified_plan, self.pair_summary = plan_verified_pairs(self, verified_pairs, schedule_seed)
                # Exercise the actual tokenizer, masks and full lengths before the first optimizer step.
                for pos in self.verified_plan:
                    sample = self[pos]
                    if sample["stop_labels"][-1] != 1 or sample["stop_labels"].sum() != 1:
                        raise ValueError("Invalid verified continuation stop label")
                self.pair_draws.clear()
                self.runtime_stats = dict.fromkeys(self.runtime_stats, 0)
            return

        # Small pilots and local smoke tests can run on a subset of sources.
        weights = source_weights or {"mana": 3, "caramel2_replay": 2}
        self.index_map: List[int] = []
        for idx, item in enumerate(self.items):
            rep = max(1, int(weights.get(item["source"], 1)))
            self.index_map.extend([idx] * rep)

    def __len__(self) -> int:
        return len(self.index_map)

    def pair_stats(self):
        return dict(self.pair_summary, actual_by_speaker=dict(self.pair_draws),
                    actual_share=sum(self.pair_draws.values()) / max(self.runtime_stats["total_items"], 1))

    def _pick_same_speaker_other(self, idx: int, spliced_idx: Optional[int] = None) -> Optional[int]:
        key = speaker_key(self.items[idx])
        if key is None:
            return None
        pool = self.by_speaker[key]
        if len(pool) <= (2 if spliced_idx is not None else 1):
            return None
        rec_a = recording_group_id(self.items[idx])
        rec_b = recording_group_id(self.items[spliced_idx]) if spliced_idx is not None else ""

        def _valid(cand: int) -> bool:
            if cand == idx or cand == spliced_idx:
                return False
            crec = recording_group_id(self.items[cand])
            if crec and (crec == rec_a or (rec_b and crec == rec_b)):
                return False
            return True

        # The reference must not contain either half of the training target or share a recording segment.
        for _ in range(8):
            cand = self.rng.choice(pool)
            if _valid(cand):
                return cand
        cands = [i for i in pool if _valid(i)]
        return self.rng.choice(cands) if cands else None

    def _pick_continuation_prev(self, idx: int) -> Optional[int]:
        """Pick a verified consecutive predecessor clip for rolling audio-continuation training.

        When `verified_adjacent_only=True` (default), strictly returns a verified consecutive
        segment from the same recording/document (`self.adjacent_prev`), never unrelated utterances.
        """
        if self.items[idx].get("_allowlist_target_only"):
            return None
        if idx in self.adjacent_prev:
            return self.adjacent_prev[idx]
        if self.verified_adjacent_only:
            return None
        if self.continuation_sources and self.items[idx].get("source") not in self.continuation_sources:
            return None
        key = speaker_key(self.items[idx])
        if key is None:
            return None
        pool = self.by_speaker[key]
        if len(pool) <= 1:
            return None
        cur_item = self.items[idx]
        cur_lang = cur_item.get("lang", "fa")
        cur_rec = recording_group_id(cur_item)

        same_rec: List[int] = []
        any_valid: List[int] = []
        candidates = pool if len(pool) <= 24 else self.rng.sample(pool, 24)
        for cand in candidates:
            if cand == idx:
                continue
            other = self.items[cand]
            if other.get("lang", "fa") != cur_lang:
                continue
            if int(other["latents"].shape[0]) > self.max_prev_patches:
                continue
            any_valid.append(cand)
            if cur_rec and recording_group_id(other) == cur_rec:
                same_rec.append(cand)
        if same_rec:
            return self.rng.choice(same_rec)
        return self.rng.choice(any_valid) if any_valid else None

    def _is_english_item(self, item: dict) -> bool:
        return item.get("source") == "caramel2_replay" or item.get("lang", "fa") == "en"

    def _resolve_raw_and_phon(self, item: dict) -> Tuple[str, Optional[str], bool]:
        is_en = self._is_english_item(item)
        raw = item["text"]
        if is_en:
            return raw, None, True
        return raw, self.phoneme_map.get(item["id"]), False

    def _resolve_text(self, item: dict) -> str:
        if self.text_mode == "hybrid":
            raw, ph, is_en = self._resolve_raw_and_phon(item)
            return format_hybrid_text(
                raw,
                ph,
                is_english=is_en,
                phon_drop_prob=self.phoneme_drop_prob,
                rng=self.rng,
            )
        if self.text_mode == "phoneme":
            if not self._is_english_item(item):
                ph = self.phoneme_map.get(item["id"])
                if ph:
                    return ph
            return item["text"]
        return _mix_harakat(item["text"], item.get("text_harakat", ""), self.rng)

    def _resolve_pair_text(self, first: dict, second: dict, sep: str = " ") -> str:
        """Format two sequential utterances (pause-splice or rolling continuation) cleanly."""
        if self.text_mode == "hybrid":
            r1, p1, e1 = self._resolve_raw_and_phon(first)
            r2, p2, e2 = self._resolve_raw_and_phon(second)
            raw_comb = f"{r1.strip()}{sep}{r2.strip()}"
            if e1 and e2:
                return raw_comb
            ph1 = p1 if p1 is not None else r1
            ph2 = p2 if p2 is not None else r2
            ph_comb = f"{ph1.strip()}{sep}{ph2.strip()}"
            return format_hybrid_text(
                raw_comb,
                ph_comb,
                is_english=False,
                phon_drop_prob=self.phoneme_drop_prob,
                rng=self.rng,
            )
        return f"{self._resolve_text(first)}{sep}{self._resolve_text(second)}"

    def __getitem__(self, pos: int) -> Dict[str, torch.Tensor]:
        idx = self.index_map[pos]
        item = self.items[idx]
        spliced_idx = None
        prev_idx = None
        prev_patches: Optional[torch.Tensor] = None
        style = resolve_clean_style(item)
        text = self._resolve_text(item)
        latents = item["latents"]  # (T_p, 4, 64) float16

        # Option A: Rolling audio-continuation prefix (prev_text + curr_text, prev_patches with loss_mask=0)
        triple = self.verified_plan.get(pos)
        if triple is not None:
            prev_idx, target, ref_idx, speaker = triple
            if target != idx:
                raise RuntimeError("Verified history schedule changed")
            prev_patches = self.items[prev_idx]["latents"]
            text = self._resolve_pair_text(self.items[prev_idx], item, sep=" ")
        elif not self.verified_plan and self.continuation_prob > 0.0 and self.rng.random() < self.continuation_prob:
            cand_prev = self._pick_continuation_prev(idx)
            if cand_prev is not None:
                prev_item = self.items[cand_prev]
                p_lat = prev_item["latents"]
                if p_lat.shape[0] <= self.max_prev_patches and p_lat.shape[0] + latents.shape[0] <= 170:
                    prev_idx = cand_prev
                    prev_patches = p_lat
                    text = self._resolve_pair_text(prev_item, item, sep=" ")

        # Option B: Same-speaker <p:200/500/900> pause splicing in latent space (when not continuation)
        if (
            prev_patches is None
            and self.pause_splice_prob > 0
            and can_pause_splice(item)
            and self.rng.random() < self.pause_splice_prob
            and "<p:" not in item["text"]
        ):
            other_idx = self._pick_same_speaker_other(idx)
            if other_idx is not None:
                other = self.items[other_idx]
                if other.get("lang", "fa") == item.get("lang", "fa") and can_pause_splice(other):
                    tag = self.rng.choice(tuple(PAUSE_PATCH_COUNTS.keys()))
                    n_sil = PAUSE_PATCH_COUNTS[tag]
                    if latents.shape[0] + n_sil + other["latents"].shape[0] <= 140:
                        text = self._resolve_pair_text(item, other, sep=f" {tag} ")
                        sil = self.silence_patch.repeat(n_sil, 1, 1)
                        latents = torch.cat([latents, sil, other["latents"]], dim=0)
                        spliced_idx = other_idx

        # Build style-prefixed text tokens + AUDIO_START_ID
        style_desc = CARAMEL_STYLES.get(style, "")
        prompt_text = f"({style_desc}){text}" if style_desc else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]

        # Optional reference speaker audio prefix [103, ref_patches, 104] (loss_mask = 0)
        exclude_other = prev_idx if prev_idx is not None else spliced_idx
        ref_patches = None
        if triple is not None:
            ref_patches = self.items[ref_idx]["latents"]
        elif self.ref_audio_prob > 0 and self.rng.random() < self.ref_audio_prob:
            ref_idx = self._pick_same_speaker_other(idx, exclude_other)
            if ref_idx is not None:
                rp = self.items[ref_idx]["latents"]
                if rp.shape[0] > self.max_ref_patches:
                    start = self.rng.randint(0, rp.shape[0] - self.max_ref_patches)
                    rp = rp[start : start + self.max_ref_patches]
                ref_patches = rp

        # Assemble unified sequence tensors
        n_tgt = latents.shape[0]
        n_prev = prev_patches.shape[0] if prev_patches is not None else 0
        n_txt = len(text_ids)
        n_ref = (ref_patches.shape[0] + 2) if ref_patches is not None else 0
        total_len = n_ref + n_txt + n_prev + n_tgt
        if triple is not None:
            if total_len > self.max_total_len or not n_prev or not n_ref:
                raise ValueError("Verified pair would drop history or reference")
            self.pair_draws[speaker] += 1

        # If too long, drop ref prefix first; if still too long, fall back to single-utterance target
        if total_len > self.max_total_len and ref_patches is not None:
            ref_patches = None
            n_ref = 0
            total_len = n_txt + n_prev + n_tgt
            self.runtime_stats["ref_dropped_budget"] += 1
        if total_len > self.max_total_len and prev_patches is not None:
            prev_patches = None
            n_prev = 0
            text = self._resolve_text(item)
            prompt_text = f"({style_desc}){text}" if style_desc else text
            text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
            n_txt = len(text_ids)
            total_len = n_txt + n_tgt
            self.runtime_stats["hist_dropped_budget"] += 1

        self.runtime_stats["total_items"] += 1
        if prev_patches is not None:
            if ref_patches is not None:
                self.runtime_stats["cont_with_ref"] += 1
            else:
                self.runtime_stats["cont_no_ref"] += 1
            prev_src = str(self.items[prev_idx].get("source") or "") if prev_idx is not None else ""
            src_key = f"cont_src_{prev_src}"
            if src_key in self.runtime_stats:
                self.runtime_stats[src_key] += 1
            else:
                self.runtime_stats["cont_src_other"] += 1
        else:
            if ref_patches is not None:
                self.runtime_stats["single_with_ref"] += 1
            else:
                self.runtime_stats["single_no_ref"] += 1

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

        if prev_patches is not None:
            audio_feats[cur : cur + n_prev] = prev_patches
            audio_mask[cur : cur + n_prev] = 1.0
            # Continuation prefix is teacher-forced context only (loss_mask=0, stop_labels=0)
            cur += n_prev

        audio_feats[cur : cur + n_tgt] = latents
        audio_mask[cur : cur + n_tgt] = 1.0
        loss_mask[cur : cur + n_tgt] = 1.0
        stop_labels[cur + n_tgt - 1] = 1

        sample: Dict[str, torch.Tensor] = {
            "text_tokens": tokens,
            "text_mask": text_mask,
            "audio_feats": audio_feats,
            "audio_mask": audio_mask,
            "loss_mask": loss_mask,
            "stop_labels": stop_labels,
        }
        if self.include_style_vec:
            s_vec = extract_training_style_vector(item, style_name=style, corpus_stats=self.corpus_prosody_stats)
            sample["style_vec"] = torch.tensor(s_vec, dtype=torch.float32)
        return sample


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

    out: Dict[str, torch.Tensor] = {
        "text_tokens": text_tokens,
        "text_mask": text_mask,
        "audio_feats": audio_feats,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "stop_labels": stop_labels,
    }
    if "style_vec" in batch[0]:
        out["style_vec"] = torch.stack([b["style_vec"] for b in batch], dim=0)
    return out
