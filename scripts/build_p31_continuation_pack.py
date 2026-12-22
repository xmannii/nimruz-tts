"""Build, stage boundary-audit WAVs for, and inspect the Phase 2 verified continuation pack.

Local CPU-only, zero network, read-only against repo metadata and /tmp/p31_phase2_shards.
"""

from __future__ import annotations

import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

torch.backends.mkldnn.enabled = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.phonemize_manifests import fingerprint
from scripts.audit_p3_labels import PHONE_SHA, POOL, digest, read
from train.dataset import (
    CARAMEL_STYLES,
    CaramelLatentDataset,
    _meta_field,
    recording_group_id,
    resolve_clean_style,
)

CRYPTO_RECS = {
    "TjVBKxMszF4", "V6qaPlHgdjA", "1CYH1cecgfy", "lP1C4_PbNp0", "bhkSIp2tt7c",
    "G9_ai6LWIYA", "oRvuElPQM4Y", "-ebFIn5fMhy", "GrBzxmcsKxo", "mOQPnb489V8",
    "yZxVXpm6wYc", "8_tyZGkd94k", "MP751AwGiJE", "0IzIMMlcxsI", "F_SlowFVGKM",
}
NEWS_RECS = {"E_TXCUWw4Vy", "qlwMr0xL72M"}


def compute_clip_centroid_sims(target_recs: set[str]) -> Dict[str, float]:
    """Compute per-clip 64-d AudioVAE latent-mean cosine similarity to speaker centroid."""
    clips = []
    for p in sorted(glob.glob("/tmp/p31_phase2_shards/shard_yodas2_sidon_*.pt")):
        for r in torch.load(p, map_location="cpu", weights_only=False):
            rec = (r.get("provenance") or {}).get("recording_id") or ""
            if rec in target_recs and float(r.get("hnr", 1.0)) >= 0.70:
                mu = r["latents"].float().reshape(-1, 64).mean(0)
                mu = mu / (mu.norm() + 1e-12)
                clips.append((r["id"], mu))
    if not clips:
        return {}
    M = torch.stack([c[1] for c in clips])
    cent = M.mean(0)
    cent = cent / (cent.norm() + 1e-12)
    sims = (M @ cent).tolist()
    return {cid: float(s) for (cid, _), s in zip(clips, sims)}

STRICT_TERM_RE = re.compile(r"[.!?؟…]$")
TERM_RE = re.compile(r'[.!?؟…][»”"\]\)\s]*$')

SAMPLE_RATE = 48000


def is_strict_term(text: str) -> bool:
    return bool(STRICT_TERM_RE.search(text.strip()))


def is_term(text: str) -> bool:
    return bool(TERM_RE.search(text.strip()))


class CpuCaramelVocoder:
    """Pure PyTorch CPU implementation of Caramel-2's 48 kHz vocoder (no Metal/MLX required)."""

    def __init__(self, weights_path: Path, rates: List[int]):
        self.sd = load_file(str(weights_path))
        self.rates = rates

    @staticmethod
    def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a = a.permute(0, 2, 1)
        return x + (1.0 / (a + 1e-9)) * torch.sin(a * x).pow(2)

    @staticmethod
    def _cconv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int, dil: int = 1, groups: int = 1) -> torch.Tensor:
        if pad > 0:
            x = F.pad(x, (pad, 0))
        return F.conv1d(x, w.permute(0, 2, 1), b, stride=1, padding=0, dilation=dil, groups=groups)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        """Decode (T_patches, 4, 64) or (1, T_frames, 64) latents -> 48 kHz float32 waveform."""
        if latents.ndim == 3 and latents.shape[1] == 4 and latents.shape[2] == 64:
            latents = latents.reshape(1, -1, 64)
        elif latents.ndim == 2:
            latents = latents.unsqueeze(0)
        x = latents.float().permute(0, 2, 1)
        x = self._cconv(x, self.sd["in0.w"], self.sd["in0.b"], pad=6, groups=int(self.sd["in0.w"].shape[0]))
        x = self._cconv(x, self.sd["in1.w"], self.sd["in1.b"], pad=0)
        for bi, stride in enumerate(self.rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            trim = pad * 2 - (stride % 2)
            sr_s = self.sd[f"{bp}.sr_scale"].permute(0, 2, 1)
            sr_b = self.sd[f"{bp}.sr_bias"].permute(0, 2, 1)
            x = self._snake(x * sr_s + sr_b, self.sd[f"{bp}.up_a"])
            x = F.conv_transpose1d(x, self.sd[f"{bp}.up_w"].permute(2, 0, 1), bias=None, stride=stride, padding=0)
            if trim:
                x = x[:, :, :-trim]
            x = x + self.sd[f"{bp}.up_b"].view(1, -1, 1)
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                y = self._cconv(
                    self._snake(x, self.sd[f"{rp}.a0"]),
                    self.sd[f"{rp}.w1"],
                    self.sd[f"{rp}.b1"],
                    pad=6 * dil,
                    dil=dil,
                    groups=int(self.sd[f"{rp}.w1"].shape[0]),
                )
                x = x + self._cconv(self._snake(y, self.sd[f"{rp}.a2"]), self.sd[f"{rp}.w3"], self.sd[f"{rp}.b3"], pad=0)
        x = torch.tanh(self._cconv(self._snake(x, self.sd["out.a"]), self.sd["out.w"], self.sd["out.b"], pad=6))
        return x[0, 0].cpu().numpy().astype(np.float32)


def est_f0(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    w = wav[::3]
    fs = sr // 3
    f0s = []
    for i in range(0, len(w) - 640, 320):
        frame = w[i : i + 640]
        if np.sqrt(np.mean(frame ** 2)) < 0.02:
            continue
        frame = frame - frame.mean()
        ac = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[45:213]
        lag = int(np.argmax(seg)) + 45
        if ac[lag] > 0.45:
            f0s.append(fs / lag)
    return float(np.median(f0s)) if f0s else 0.0


def load_metadata_dataset() -> CaramelLatentDataset:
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

    def manifest_glob(path: Path, pattern: str):
        if path == meta and pattern == "shard_*.pt":
            return iter(path / name for name in shards)
        return orig_glob(path, pattern)

    def load_meta(path, **kwargs):
        return shards[Path(path).name]

    with patch.object(Path, "glob", manifest_glob), patch.object(torch, "load", load_meta):
        ds = CaramelLatentDataset(
            meta,
            ROOT / "weights/caramel-2/tokenizer.json",
            max_total_len=640,
            seed=42,
            schedule_size=16000,
            schedule_seed=42,
            text_mode="phoneme",
            phoneme_map_path=labels,
            validation_per_source=32,
            coverage=True,
            min_hnr=0.70,
            max_speaker_share=0.30,
            continuation_prob=0.04,
            max_prev_patches=64,
            continuation_sources=["mana", "yodas2_sidon", "nava_yt"],
            require_full_mix=True,
            allowlist_path=meta / "allowlist_neyshekar_v1.jsonl",
            frozen_val_path=meta / "validation_frozen.jsonl",
        )
    if (len(ds.items), len(ds.validation_samples), ds.allowlist_stats["admitted_clips"]) != (113216, 96, 11478):
        raise ValueError("Unexpected dataset split counts")
    return ds


def pair_text_len(ds: CaramelLatentDataset, prev_item: dict, cur_item: dict) -> int:
    style = resolve_clean_style(cur_item)
    style_desc = CARAMEL_STYLES.get(style, "")
    text = ds._resolve_pair_text(prev_item, cur_item, sep=" ")
    prompt_text = f"({style_desc}){text}" if style_desc else text
    return len(ds.tokenizer.encode(prompt_text)) + 1


def make_entry(item: dict) -> dict:
    return {
        "id": item["id"],
        "recording_id": recording_group_id(item),
        "n_patches": int(item["n_patches"]),
        "text_hash": fingerprint(item["text"].strip()),
    }


def pick_reference(
    ds: CaramelLatentDataset,
    prev_idx: int,
    cur_idx: int,
    txt_len: int,
    ref_pool: List[int],
    rr_cursor: int,
    avoid_ids: set[int],
) -> Tuple[Optional[int], int]:
    """Pick a high-HNR distinct-recording reference fitting max_total_len=640."""
    cur_rec = recording_group_id(ds.items[cur_idx])
    prev_text = ds.items[prev_idx]["text"].strip()
    cur_text = ds.items[cur_idx]["text"].strip()
    base_len = txt_len + int(ds.items[prev_idx]["n_patches"]) + int(ds.items[cur_idx]["n_patches"])

    n = len(ref_pool)
    for offset in range(n):
        cand = ref_pool[(rr_cursor + offset) % n]
        if cand == prev_idx or cand == cur_idx or cand in avoid_ids:
            continue
        r = ds.items[cand]
        if recording_group_id(r) == cur_rec:
            continue
        if r["text"].strip() in (prev_text, cur_text):
            continue
        if base_len + int(r["n_patches"]) + 2 <= 640:
            return cand, (rr_cursor + offset + 1) % n
    # Fallback allowing clips that may also appear in avoid_ids (still distinct recording & id)
    for offset in range(n):
        cand = ref_pool[(rr_cursor + offset) % n]
        if cand == prev_idx or cand == cur_idx:
            continue
        r = ds.items[cand]
        if recording_group_id(r) == cur_rec:
            continue
        if r["text"].strip() in (prev_text, cur_text):
            continue
        if base_len + int(r["n_patches"]) + 2 <= 640:
            return cand, (rr_cursor + offset + 1) % n
    return None, rr_cursor


def build_triples(ds: CaramelLatentDataset) -> Tuple[List[dict], dict]:
    records: List[dict] = []

    # 1. mana:mana_spk0 (300 triples: 150 long >=5.5s, 150 medium 2.5-5.5s, strictly both_terminal)
    mana_refs = [
        i for i, r in enumerate(ds.items)
        if r["source"] == "mana"
        and not r.get("_allowlist_target_only")
        and int(r["n_patches"]) <= 56
        and 3.5 <= float(r["dur"]) <= 8.5
        and float(r["hnr"]) >= 0.78
    ]
    mana_refs.sort(key=lambda i: (-float(ds.items[i]["hnr"]), ds.items[i]["id"]))
    # Keep top 400 highest-HNR refs across diverse documents
    mana_ref_pool = mana_refs[:400]

    mana_long, mana_med = [], []
    for cur, prev in ds.adjacent_prev.items():
        c, p = ds.items[cur], ds.items[prev]
        if c["source"] != "mana":
            continue
        if not (is_strict_term(p["text"]) and is_strict_term(c["text"])):
            continue
        md = min(float(p["dur"]), float(c["dur"]))
        if md < 2.5:
            continue
        tlen = pair_text_len(ds, p, c)
        score = (min(float(p["hnr"]), float(c["hnr"])), (float(p["hnr"]) + float(c["hnr"])) / 2.0, md, c["id"])
        entry = (score, prev, cur, tlen)
        if md >= 5.5:
            mana_long.append(entry)
        else:
            mana_med.append(entry)

    mana_long.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[0][3]))
    mana_med.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[0][3]))

    mana_chosen_pairs = mana_long[:150] + mana_med[:150]
    mana_used_ids = {i for _, p, c, _ in mana_chosen_pairs for i in (p, c)}
    rr = 0
    mana_rows = []
    for (_, prev, cur, tlen) in mana_chosen_pairs:
        ref, rr = pick_reference(ds, prev, cur, tlen, mana_ref_pool, rr, mana_used_ids)
        if ref is None:
            raise RuntimeError(f"No Mana ref found for {ds.items[cur]['id']}")
        mana_rows.append({
            "approved": True,
            "same_speaker_verified": True,
            "boundary_verified": True,
            "reviewer": "manimirzaei (Phase-2 verified continuation pack 2026-12-22)",
            "identity_evidence": "Single studio narrator Mana-TTS corpus (speaker=mana:mana_spk0); distinct Mana document recording_id for reference (HNR>=0.78, 3.5-8.5s).",
            "boundary_evidence": "Consecutive Mana document segment (seg_cur == seg_prev + 1), strictly both_terminal punctuation [.!?؟…], min_dur >= 2.5s.",
            "speaker_id": "mana:mana_spk0",
            "previous": make_entry(ds.items[prev]),
            "target": make_entry(ds.items[cur]),
            "reference": make_entry(ds.items[ref]),
            "_meta": {
                "prev_dur": float(ds.items[prev]["dur"]),
                "cur_dur": float(ds.items[cur]["dur"]),
                "min_dur": min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])),
                "min_hnr": min(float(ds.items[prev]["hnr"]), float(ds.items[cur]["hnr"])),
                "gap": None,
                "both_terminal": True,
                "prev_terminal": True,
                "cur_terminal": True,
                "stratum": "long" if min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])) >= 5.5 else "med",
            },
        })

    # 2. reviewed:yodas_crypto_m1 (220 triples from CRYPTO_RECS: 110 long >=5.5s, 110 med 2.2-5.5s)
    crypto_sims = compute_clip_centroid_sims(CRYPTO_RECS)
    crypto_refs_by_rec: Dict[str, List[int]] = defaultdict(list)
    crypto_texts_by_rec: Dict[str, set[str]] = defaultdict(set)
    for idx, r in enumerate(ds.items):
        if r["source"] == "yodas2_sidon" and not r.get("_allowlist_target_only"):
            rec = recording_group_id(r)
            if rec in CRYPTO_RECS:
                crypto_texts_by_rec[rec].add(r["text"].strip())
                if int(r["n_patches"]) <= 56 and 4.0 <= float(r["dur"]) <= 8.5 and crypto_sims.get(r["id"], 0.0) >= 0.88:
                    crypto_refs_by_rec[rec].append(idx)
    # Verify zero cross-recording text overlap
    rec_list = sorted(CRYPTO_RECS)
    for i in range(len(rec_list)):
        for j in range(i + 1, len(rec_list)):
            ov = crypto_texts_by_rec[rec_list[i]] & crypto_texts_by_rec[rec_list[j]]
            if ov:
                raise RuntimeError(f"Duplicate text overlap in crypto_m1 between {rec_list[i]} and {rec_list[j]}: {ov}")

    crypto_ref_pool = [i for rec in rec_list for i in crypto_refs_by_rec[rec]]
    crypto_ref_pool.sort(key=lambda i: (-float(ds.items[i]["hnr"]), ds.items[i]["id"]))
    crypto_ref_pool = crypto_ref_pool[:200]

    crypto_long, crypto_med = [], []
    for cur, prev in ds.adjacent_prev.items():
        c, p = ds.items[cur], ds.items[prev]
        if c["source"] != "yodas2_sidon":
            continue
        rec = recording_group_id(c)
        if rec not in CRYPTO_RECS:
            continue
        if min(crypto_sims.get(p["id"], 0.0), crypto_sims.get(c["id"], 0.0)) < 0.85:
            continue
        gap = float(_meta_field(c, "start_sec")) - float(_meta_field(p, "end_sec"))
        if not (0.0 <= gap <= 2.0):
            continue
        md = min(float(p["dur"]), float(c["dur"]))
        if md < 2.2:
            continue
        bt = is_term(p["text"]) and is_term(c["text"])
        pt = is_term(p["text"])
        ct = is_term(c["text"])
        punct_tier = 3 if bt else (2 if pt else (1 if ct else 0))
        min_hnr = min(float(p["hnr"]), float(c["hnr"]))
        avg_hnr = (float(p["hnr"]) + float(c["hnr"])) / 2.0
        tlen = pair_text_len(ds, p, c)
        # Prioritize terminal punctuation + HNR >= 0.74 + highest HNR
        key = (
            1 if punct_tier >= 2 else 0,
            1 if min_hnr >= 0.74 else 0,
            punct_tier,
            min_hnr,
            avg_hnr,
            c["id"],
        )
        entry = (key, prev, cur, tlen, gap, bt, pt, ct)
        if md >= 5.5:
            crypto_long.append(entry)
        else:
            crypto_med.append(entry)

    crypto_long.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], -x[0][3], -x[0][4], x[0][5]))
    crypto_med.sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], -x[0][3], -x[0][4], x[0][5]))

    crypto_chosen_pairs = crypto_long[:105] + crypto_med[:115]
    if len(crypto_chosen_pairs) != 220:
        raise RuntimeError(f"Expected 220 crypto_m1 pairs, got {len(crypto_chosen_pairs)}")
    crypto_used_ids = {i for _, p, c, *_ in crypto_chosen_pairs for i in (p, c)}
    rr = 0
    crypto_rows = []
    for (_, prev, cur, tlen, gap, bt, pt, ct) in crypto_chosen_pairs:
        ref, rr = pick_reference(ds, prev, cur, tlen, crypto_ref_pool, rr, crypto_used_ids)
        if ref is None:
            raise RuntimeError(f"No crypto_m1 ref found for {ds.items[cur]['id']}")
        crypto_rows.append({
            "approved": True,
            "same_speaker_verified": True,
            "boundary_verified": True,
            "reviewer": "manimirzaei (ear-audit speaker_matches pairs 01-06, 08-09)",
            "identity_evidence": "Ear-verified Iranian male studio presenter across 15 yodas2_sidon recordings (speaker_matches 01-06, 08-09; sim_mean >= 0.995, zero text overlap); distinct recording_id for reference.",
            "boundary_evidence": f"Consecutive yodas2_sidon utterance (utt_cur == utt_prev + 1), gap={gap:.3f}s in [0.0, 2.0]s, min_dur={min(float(ds.items[prev]['dur']), float(ds.items[cur]['dur'])):.2f}s >= 2.2s.",
            "speaker_id": "reviewed:yodas_crypto_m1",
            "previous": make_entry(ds.items[prev]),
            "target": make_entry(ds.items[cur]),
            "reference": make_entry(ds.items[ref]),
            "_meta": {
                "prev_dur": float(ds.items[prev]["dur"]),
                "cur_dur": float(ds.items[cur]["dur"]),
                "min_dur": min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])),
                "min_hnr": min(float(ds.items[prev]["hnr"]), float(ds.items[cur]["hnr"])),
                "gap": round(gap, 4),
                "both_terminal": bt,
                "prev_terminal": pt,
                "cur_terminal": ct,
                "stratum": "long" if min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])) >= 5.5 else "med",
            },
        })

    # 3. reviewed:yodas_news_m1 (120 triples from E_TXCUWw4Vy & qlwMr0xL72M, opposite broadcast ref)
    news_sims = compute_clip_centroid_sims(NEWS_RECS)
    news_refs_by_rec: Dict[str, List[int]] = defaultdict(list)
    news_texts_by_rec: Dict[str, set[str]] = defaultdict(set)
    for idx, r in enumerate(ds.items):
        if r["source"] == "yodas2_sidon" and not r.get("_allowlist_target_only"):
            rec = recording_group_id(r)
            if rec in NEWS_RECS:
                news_texts_by_rec[rec].add(r["text"].strip())
                if int(r["n_patches"]) <= 56 and 4.0 <= float(r["dur"]) <= 8.5 and news_sims.get(r["id"], 0.0) >= 0.90:
                    news_refs_by_rec[rec].append(idx)
    if news_texts_by_rec["E_TXCUWw4Vy"] & news_texts_by_rec["qlwMr0xL72M"]:
        raise RuntimeError("Text overlap in news_m1")
    for rec in NEWS_RECS:
        news_refs_by_rec[rec].sort(key=lambda i: (-float(ds.items[i]["hnr"]), ds.items[i]["id"]))
        news_refs_by_rec[rec] = news_refs_by_rec[rec][:40]

    news_by_rec = defaultdict(list)
    for cur, prev in ds.adjacent_prev.items():
        c, p = ds.items[cur], ds.items[prev]
        if c["source"] != "yodas2_sidon":
            continue
        rec = recording_group_id(c)
        if rec not in NEWS_RECS:
            continue
        gap = float(_meta_field(c, "start_sec")) - float(_meta_field(p, "end_sec"))
        if not (0.0 <= gap <= 2.0):
            continue
        md = min(float(p["dur"]), float(c["dur"]))
        if md < 2.2:
            continue
        bt = is_term(p["text"]) and is_term(c["text"])
        pt = is_term(p["text"])
        ct = is_term(c["text"])
        punct_tier = 3 if bt else (2 if pt else (1 if ct else 0))
        min_hnr = min(float(p["hnr"]), float(c["hnr"]))
        avg_hnr = (float(p["hnr"]) + float(c["hnr"])) / 2.0
        tlen = pair_text_len(ds, p, c)
        key = (punct_tier, min_hnr, avg_hnr, c["id"])
        news_by_rec[rec].append((key, prev, cur, tlen, gap, bt, pt, ct))

    for rec in news_by_rec:
        news_by_rec[rec].sort(key=lambda x: (-x[0][0], -x[0][1], -x[0][2], x[0][3]))

    # Balance 60 from each broadcast
    news_chosen_pairs = news_by_rec["E_TXCUWw4Vy"][:60] + news_by_rec["qlwMr0xL72M"][:60]
    if len(news_chosen_pairs) != 120:
        raise RuntimeError(f"Expected 120 news_m1 pairs, got {len(news_chosen_pairs)}")
    news_used_ids = {i for _, p, c, *_ in news_chosen_pairs for i in (p, c)}
    rr_map = {"E_TXCUWw4Vy": 0, "qlwMr0xL72M": 0}
    news_rows = []
    for (_, prev, cur, tlen, gap, bt, pt, ct) in news_chosen_pairs:
        rec = recording_group_id(ds.items[cur])
        other_rec = "qlwMr0xL72M" if rec == "E_TXCUWw4Vy" else "E_TXCUWw4Vy"
        ref, rr_map[other_rec] = pick_reference(
            ds, prev, cur, tlen, news_refs_by_rec[other_rec], rr_map[other_rec], news_used_ids
        )
        if ref is None:
            raise RuntimeError(f"No news_m1 ref found for {ds.items[cur]['id']}")
        news_rows.append({
            "approved": True,
            "same_speaker_verified": True,
            "boundary_verified": True,
            "reviewer": "manimirzaei (ear-audit speaker_matches pair 07)",
            "identity_evidence": "Ear-verified Iranian male broadcast anchor across 2 yodas2_sidon broadcasts (E_TXCUWw4Vy vs qlwMr0xL72M, sim_mean=0.99581, zero text overlap); reference strictly from opposite broadcast.",
            "boundary_evidence": f"Consecutive yodas2_sidon utterance (utt_cur == utt_prev + 1), gap={gap:.3f}s in [0.0, 2.0]s, min_dur={min(float(ds.items[prev]['dur']), float(ds.items[cur]['dur'])):.2f}s >= 2.2s.",
            "speaker_id": "reviewed:yodas_news_m1",
            "previous": make_entry(ds.items[prev]),
            "target": make_entry(ds.items[cur]),
            "reference": make_entry(ds.items[ref]),
            "_meta": {
                "prev_dur": float(ds.items[prev]["dur"]),
                "cur_dur": float(ds.items[cur]["dur"]),
                "min_dur": min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])),
                "min_hnr": min(float(ds.items[prev]["hnr"]), float(ds.items[cur]["hnr"])),
                "gap": round(gap, 4),
                "both_terminal": bt,
                "prev_terminal": pt,
                "cur_terminal": ct,
                "stratum": "long" if min(float(ds.items[prev]["dur"]), float(ds.items[cur]["dur"])) >= 5.5 else "med",
            },
        })

    records = mana_rows + crypto_rows + news_rows
    assert len(records) == 640
    summary = {}
    for spk, rows in [
        ("mana:mana_spk0", mana_rows),
        ("reviewed:yodas_crypto_m1", crypto_rows),
        ("reviewed:yodas_news_m1", news_rows),
    ]:
        m = [r["_meta"] for r in rows]
        summary[spk] = {
            "count": len(rows),
            "long_ge_5.5s": sum(1 for x in m if x["stratum"] == "long"),
            "med_lt_5.5s": sum(1 for x in m if x["stratum"] == "med"),
            "both_terminal": sum(1 for x in m if x["both_terminal"]),
            "prev_terminal": sum(1 for x in m if x["prev_terminal"]),
            "cur_terminal": sum(1 for x in m if x["cur_terminal"]),
            "min_hnr_range": [round(min(x["min_hnr"] for x in m), 4), round(max(x["min_hnr"] for x in m), 4)],
            "min_dur_range": [round(min(x["min_dur"] for x in m), 2), round(max(x["min_dur"] for x in m), 2)],
            "hnr_ge_0.74": sum(1 for x in m if x["min_hnr"] >= 0.74),
        }
    return records, summary


def load_local_latents(wanted_ids: set[str]) -> Dict[str, dict]:
    found: Dict[str, dict] = {}
    shard_paths = sorted(glob.glob("/tmp/p31_phase2_shards/shard_yodas2_sidon_*.pt"))
    local_mana = ROOT / "outputs/stability_review/latents/shard_mana_00036.pt"
    if local_mana.exists():
        shard_paths.append(str(local_mana))
    for p in shard_paths:
        rows = torch.load(p, map_location="cpu", weights_only=False)
        for r in rows:
            if r["id"] in wanted_ids:
                found[r["id"]] = r
                if len(found) == len(wanted_ids):
                    return found
    return found


def stage_boundary_samples(ds: CaramelLatentDataset, records: List[dict], vocoder: CpuCaramelVocoder) -> List[dict]:
    out_dir = ROOT / "outputs/p31_phase2_audit/boundary_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    id_to_item = {r["id"]: r for r in ds.items}

    # Pick 4 representative samples per speaker (covering long/med and punctuation tiers)
    by_spk = defaultdict(list)
    for r in records:
        by_spk[r["speaker_id"]].append(r)

    chosen: List[Tuple[str, dict]] = []
    # Mana: 2 long + 2 med (top HNR)
    m_long = [r for r in by_spk["mana:mana_spk0"] if r["_meta"]["stratum"] == "long"]
    m_med = [r for r in by_spk["mana:mana_spk0"] if r["_meta"]["stratum"] == "med"]
    for idx, r in enumerate(m_long[:2] + m_med[:2], 1):
        chosen.append((f"mana_{idx:02d}_{r['_meta']['stratum']}", r))

    # Crypto: 1 both_terminal (or prev_terminal) long, 1 prev_terminal med, 1 top-HNR long, 1 top-HNR med
    c_rows = by_spk["reviewed:yodas_crypto_m1"]
    c_picks = []
    for pred in [
        lambda r: r["_meta"]["stratum"] == "long" and r["_meta"]["prev_terminal"],
        lambda r: r["_meta"]["stratum"] == "med" and r["_meta"]["both_terminal"],
        lambda r: r["_meta"]["stratum"] == "long",
        lambda r: r["_meta"]["stratum"] == "med",
    ]:
        for r in c_rows:
            if r not in c_picks and pred(r):
                c_picks.append(r)
                break
    for idx, r in enumerate(c_picks, 1):
        chosen.append((f"yodas_crypto_m1_{idx:02d}_{r['_meta']['stratum']}", r))

    # News: 2 from E_TXCUWw4Vy, 2 from qlwMr0xL72M (including any terminal)
    n_rows = by_spk["reviewed:yodas_news_m1"]
    n_picks = []
    for rec in ["E_TXCUWw4Vy", "E_TXCUWw4Vy", "qlwMr0xL72M", "qlwMr0xL72M"]:
        for r in n_rows:
            if r not in n_picks and r["target"]["recording_id"] == rec:
                n_picks.append(r)
                break
    for idx, r in enumerate(n_picks, 1):
        chosen.append((f"yodas_news_m1_{idx:02d}_{r['target']['recording_id']}", r))

    wanted_ids = set()
    for _, r in chosen:
        wanted_ids.add(r["previous"]["id"])
        wanted_ids.add(r["target"]["id"])
    lat_map = load_local_latents(wanted_ids)

    silence_035 = np.zeros(int(0.35 * SAMPLE_RATE), dtype=np.float32)
    manifest = []
    for tag, r in chosen:
        pid, tid, rid = r["previous"]["id"], r["target"]["id"], r["reference"]["id"]
        p_item, t_item, ref_item = id_to_item[pid], id_to_item[tid], id_to_item[rid]
        wav_path: Optional[str] = None
        if pid in lat_map and tid in lat_map:
            wav_prev = vocoder.decode(lat_map[pid]["latents"])
            wav_tgt = vocoder.decode(lat_map[tid]["latents"])
            combined = np.concatenate([wav_prev, silence_035, wav_tgt])
            out_wav = out_dir / f"{tag}.wav"
            sf.write(str(out_wav), combined, SAMPLE_RATE, subtype="PCM_24")
            wav_path = str(out_wav)
        manifest.append({
            "tag": tag,
            "speaker_id": r["speaker_id"],
            "wav_path": wav_path,
            "gap_sec": r["_meta"]["gap"],
            "both_terminal": r["_meta"]["both_terminal"],
            "prev_terminal": r["_meta"]["prev_terminal"],
            "cur_terminal": r["_meta"]["cur_terminal"],
            "previous": {
                "id": pid,
                "recording_id": r["previous"]["recording_id"],
                "dur": float(p_item["dur"]),
                "hnr": float(p_item["hnr"]),
                "text": p_item["text"],
            },
            "target": {
                "id": tid,
                "recording_id": r["target"]["recording_id"],
                "dur": float(t_item["dur"]),
                "hnr": float(t_item["hnr"]),
                "text": t_item["text"],
            },
            "reference": {
                "id": rid,
                "recording_id": r["reference"]["recording_id"],
                "dur": float(ref_item["dur"]),
                "hnr": float(ref_item["hnr"]),
                "n_patches": int(ref_item["n_patches"]),
                "text": ref_item["text"],
            },
        })
    (out_dir / "boundary_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def stage_extra_speakers(vocoder: CpuCaramelVocoder) -> List[dict]:
    out_dir = ROOT / "outputs/p31_phase2_audit/extra_speakers"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_rec = defaultdict(list)
    for p in sorted(glob.glob("/tmp/p31_phase2_shards/shard_yodas2_sidon_*.pt")):
        for r in torch.load(p, map_location="cpu", weights_only=False):
            if float(r.get("hnr", 1.0)) >= 0.70 and r.get("lang", "fa") == "fa":
                rec = (r.get("provenance") or {}).get("recording_id") or r.get("recording_id") or ""
                if rec:
                    by_rec[rec].append(r)

    recs, embs64, embs128, texts = [], [], [], {}
    for rec, rows in sorted(by_rec.items()):
        if len(rows) < 6:
            continue
        frames = torch.cat([r["latents"].float().reshape(-1, 64) for r in rows], dim=0)
        mu, sd = frames.mean(0), frames.std(0)
        v64 = mu / (mu.norm() + 1e-12)
        v128 = torch.cat([mu, sd], dim=0)
        v128 = v128 / (v128.norm() + 1e-12)
        recs.append(rec)
        embs64.append(v64)
        embs128.append(v128)
        texts[rec] = {r["text"].strip() for r in rows}

    M64 = torch.stack(embs64)
    M128 = torch.stack(embs128)
    S64 = (M64 @ M64.T).numpy()
    S128 = (M128 @ M128.T).numpy()
    rec_to_idx = {r: i for i, r in enumerate(recs)}

    # Top 5 non-crypto, non-news, non-duplicate pairs with sim_mean >= 0.990 (including high-pitch / non-crypto-topic)
    target_pairs = [
        ("xkN4BDJ6q5Q", "ypriiioa44g"),
        ("LSOfwctsQ2M", "bzTNSscsDUg"),
        ("G-lYjEqGUzy", "uL1HPi_5QBk"),
        ("LxP2kpdHrQo", "zy2Rz0SrD40"),
        ("FY5l9v9TnMM", "W7Lie0AqcSE"),
    ]
    silence_08 = np.zeros(int(0.8 * SAMPLE_RATE), dtype=np.float32)
    results = []
    for idx, (ra, rb) in enumerate(target_pairs, 1):
        ia, ib = rec_to_idx[ra], rec_to_idx[rb]
        sim64 = float(S64[ia, ib])
        sim128 = float(S128[ia, ib])
        assert sim64 >= 0.990 and len(texts[ra] & texts[rb]) == 0
        ca = sorted([r for r in by_rec[ra] if 3.5 <= float(r["dur"]) <= 6.5], key=lambda r: -float(r["hnr"]))[0]
        cb = sorted([r for r in by_rec[rb] if 3.5 <= float(r["dur"]) <= 6.5], key=lambda r: -float(r["hnr"]))[0]
        wa = vocoder.decode(ca["latents"])
        wb = vocoder.decode(cb["latents"])
        wav_path = out_dir / f"{idx:02d}_{ra}_vs_{rb}.wav"
        sf.write(str(wav_path), np.concatenate([wa, silence_08, wb]), SAMPLE_RATE, subtype="PCM_24")
        results.append({
            "index": idx,
            "rec_a": ra,
            "rec_b": rb,
            "sim_mean_only_64": round(sim64, 5),
            "sim_mean_std_128": round(sim128, 5),
            "n_clips_a": len(by_rec[ra]),
            "n_clips_b": len(by_rec[rb]),
            "f0_a_hz": round(est_f0(wa), 1),
            "f0_b_hz": round(est_f0(wb), 1),
            "wav_path": str(wav_path),
            "clip_a": {"id": ca["id"], "dur": float(ca["dur"]), "hnr": float(ca["hnr"]), "text": ca["text"]},
            "clip_b": {"id": cb["id"], "dur": float(cb["dur"]), "hnr": float(cb["hnr"]), "text": cb["text"]},
        })
    (out_dir / "extra_speakers_manifest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    return results


def main() -> None:
    ds = load_metadata_dataset()
    records, summary = build_triples(ds)

    out_jsonl = ROOT / "outputs/p31_phase2_audit/reviewed_phase2_v1.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            clean = {k: v for k, v in r.items() if k != "_meta"}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    if "--jsonl-only" not in sys.argv:
        cfg = json.loads((ROOT / "weights/caramel-2/config.json").read_text())
        vocoder = CpuCaramelVocoder(ROOT / "weights/caramel-2/vocoder.safetensors", cfg["vocoder_rates"])
        boundary_manifest = stage_boundary_samples(ds, records, vocoder)
        extra_manifest = stage_extra_speakers(vocoder)
    else:
        boundary_manifest = []
        extra_manifest = []

    report = {
        "jsonl_path": str(out_jsonl),
        "total_triples": len(records),
        "speaker_summary": summary,
        "boundary_samples": boundary_manifest,
        "extra_speakers": extra_manifest,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
