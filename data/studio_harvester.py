"""Studio-grade Persian audio harvester, dual-STT verifier, and staging bundler.

Reuses Notebook 08/09 pitch-unbiased acoustics, Nava ASR, and AudioVAE V2
without modifying production manifests or frozen training splits. Every staged
clip remains quarantined with approved=False until human review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tempfile
import time
from typing import Any, Callable, Iterable
import urllib.request
import zipfile

import numpy as np
import soundfile as sf
from scipy import signal

from data.recover_neyshekar import (
    ASR,
    ASR_REV,
    SNAPSHOT,
    acoustics,
    entries,
    fingerprint,
    make_recognizer,
    write_rows,
)
from data.recover_mana import VAE_REV, encode_batch
from nimruz_tts.eval_bench import wer_cer
from nimruz_tts.textnorm import normalize_for_scoring, normalize_for_tts

VERSION = "harvester10-v1"
DEFAULT_FROZEN_PATHS = (
    Path("validation_frozen.jsonl"),
    Path("outputs/recovery_08/validation_frozen.jsonl"),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_dedup_key(text: str) -> str:
    norm = normalize_for_scoring(text or "")
    return "".join(ch for ch in norm.translate(str.maketrans("يىك", "ییک")).lower() if ch.isalnum())


def load_frozen_validation_hashes(path: Path | None = None) -> set[str]:
    """Load frozen held-out validation text hashes so no candidate leaks into train."""
    targets = [path] if path is not None else list(DEFAULT_FROZEN_PATHS)
    hashes: set[str] = set()
    for p in targets:
        if p is not None and p.is_file():
            for row in entries(p):
                if row.get("text_hash"):
                    hashes.add(str(row["text_hash"]))
                elif row.get("text"):
                    hashes.add(fingerprint(str(row["text"])))
            return hashes
    if path is not None and not path.is_file():
        raise FileNotFoundError(f"Frozen validation file not found: {path}")
    return hashes


def load_exclude_text_keys(paths: Iterable[Path] = ()) -> set[str]:
    """Load normalized text hashes/keys to deduplicate against existing ingested sets."""
    excluded: set[str] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Exclude-texts file not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                obj = json.loads(line)
                if obj.get("text"):
                    excluded.add(text_dedup_key(obj["text"]))
                if obj.get("text_hash"):
                    excluded.add(str(obj["text_hash"]))
            else:
                excluded.add(line)
                excluded.add(text_dedup_key(line))
    return excluded


def is_excluded_text(text: str, frozen_hashes: set[str], exclude_keys: set[str] | None = None) -> str | None:
    """Return exclusion reason if text matches frozen validation or dedup sets."""
    norm_tts = normalize_for_tts(text, expand_numbers=True, keep_harakat=True)
    h_raw = fingerprint(text)
    h_norm = fingerprint(norm_tts)
    if h_raw in frozen_hashes or h_norm in frozen_hashes:
        return "validation_leak"
    if exclude_keys:
        dk = text_dedup_key(norm_tts)
        if h_raw in exclude_keys or h_norm in exclude_keys or (dk and dk in exclude_keys):
            return "duplicate_text"
    return None


def _frame_rms(y: np.ndarray, frame_len: int = 400, hop_len: int = 160) -> np.ndarray:
    if len(y) < frame_len:
        return np.array([float(np.sqrt(np.mean(y**2) + 1e-14))], dtype=np.float32)
    win = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop_len]
    return np.sqrt(np.mean(win**2, axis=1) + 1e-14).astype(np.float32)


def _legacy_hnr(y: np.ndarray, sr: int = 16000) -> float:
    """Compute legacy autocorrelation HNR proxy solely for backwards diagnostic comparison."""
    try:
        from data.extract_latents import acoustic_metrics
        return round(float(acoustic_metrics(y)["hnr"]), 4)
    except Exception:
        frame = int(0.03 * sr)
        hop = int(0.01 * sr)
        if len(y) < frame * 2:
            return 0.0
        scores = []
        lo, hi = max(1, sr // 400), sr // 60
        for start in range(0, len(y) - frame, hop * 4):
            seg = y[start:start + frame]
            energy = float(np.dot(seg, seg))
            if energy < 1e-6:
                continue
            ac = np.correlate(seg, seg, mode="full")[frame - 1:]
            peak = float(np.max(ac[lo:min(hi, len(ac))]))
            scores.append(max(0.0, min(1.0, peak / (energy + 1e-12))))
        return round(float(np.median(scores)), 4) if scores else 0.0


def studio_acoustics(y: np.ndarray, sr: int = 16000, raw_clip_share: float = 0.0) -> dict[str, Any]:
    """Pitch-unbiased studio acoustic diagnostics.

    Combines Notebook 08 periodicity/contrast metrics (so low-pitch male voices
    are never penalized) with studio-grade SNR, high-band bandwidth, and
    background spectral flatness checks.
    """
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim != 1 or len(arr) < sr or not np.isfinite(arr).all():
        raise ValueError("Expected at least 1s of finite mono speech")
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        arr = signal.resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        sr = 16000

    base = acoustics(arr)
    rms = _frame_rms(arr, frame_len=400, hop_len=160)
    q15, q85 = np.percentile(rms, [15, 85])
    snr_proxy_db = float(20.0 * math.log10((float(q85) + 1e-9) / (float(q15) + 1e-9)))

    # Power spectral density for bandwidth (highband_ratio) check.
    nperseg = min(512, len(arr))
    freqs, psd = signal.welch(arr, fs=sr, nperseg=nperseg)
    band_full = (freqs >= 300.0) & (freqs <= 7500.0)
    band_high = (freqs >= 3500.0) & (freqs <= 7500.0)
    full_e = float(np.sum(psd[band_full])) + 1e-16
    high_e = float(np.sum(psd[band_high]))
    highband_ratio = float(high_e / full_e)

    # Background spectral flatness on lowest-energy 20% frames (broadband hiss detector).
    frame_len, hop_len = 512, 160
    if len(arr) >= frame_len:
        frames = np.lib.stride_tricks.sliding_window_view(arr, frame_len)[::hop_len]
        f_rms = np.sqrt(np.mean(frames**2, axis=1))
        thresh = np.percentile(f_rms, 20)
        bg = frames[f_rms <= max(thresh, 1e-9)]
        if len(bg) > 0:
            win = np.hanning(frame_len).astype(np.float32)
            mag = np.abs(np.fft.rfft(bg * win, axis=1)) ** 2 + 1e-16
            # Skip DC bin
            mag = mag[:, 1:]
            geo = np.exp(np.mean(np.log(mag), axis=1))
            ari = np.mean(mag, axis=1) + 1e-16
            spectral_flatness_bg = float(np.median(geo / ari))
        else:
            spectral_flatness_bg = 0.0
    else:
        spectral_flatness_bg = 0.0

    return {
        "periodicity": round(float(base["periodicity"]), 4),
        "contrast_db": round(float(base["contrast_db"]), 3),
        "periodic_share": round(float(base["periodic_share"]), 4),
        "active_share": round(float(base["active_share"]), 4),
        "pitch_hz": round(float(base["pitch_hz"]), 2) if base["pitch_hz"] is not None else None,
        "f0_hz": round(float(base["pitch_hz"]), 2) if base["pitch_hz"] is not None else None,
        "snr_proxy_db": round(snr_proxy_db, 3),
        "highband_ratio": round(highband_ratio, 5),
        "spectral_flatness_bg": round(spectral_flatness_bg, 5),
        "clip_share": round(float(raw_clip_share), 6),
        "hnr": _legacy_hnr(arr, sr=sr),
    }


def classify_studio(
    metrics: dict[str, Any],
    cer: float | None = None,
    inter_asr_cer: float | None = None,
    strict: bool = True,
) -> tuple[str, str]:
    """Classify a candidate clip as ("review", "") or ("hold", reasons_csv)."""
    if strict:
        t_periodicity = 0.80
        t_contrast = 22.0
        t_periodic_share = 0.62
        t_active_share = 0.40
        t_snr = 20.0
        t_highband = 0.015
        t_clip = 0.001
        t_cer = 0.08
        t_inter = 0.06
    else:
        t_periodicity = 0.78
        t_contrast = 20.0
        t_periodic_share = 0.60
        t_active_share = 0.35
        t_snr = 16.0
        t_highband = 0.010
        t_clip = 0.001
        t_cer = 0.10
        t_inter = 0.08

    reasons: list[str] = []
    if float(metrics.get("periodicity", 0.0)) < t_periodicity:
        reasons.append("periodicity")
    if float(metrics.get("contrast_db", 0.0)) < t_contrast:
        reasons.append("contrast_db")
    if float(metrics.get("periodic_share", 0.0)) < t_periodic_share:
        reasons.append("periodic_share")
    if float(metrics.get("active_share", 0.0)) < t_active_share:
        reasons.append("active_share")
    if float(metrics.get("snr_proxy_db", 0.0)) < t_snr:
        reasons.append("snr_proxy_db")
    if float(metrics.get("highband_ratio", 0.0)) < t_highband:
        reasons.append("highband_ratio")
    if float(metrics.get("clip_share", 1.0)) >= t_clip:
        reasons.append("clipping")
    if cer is not None and float(cer) > t_cer:
        reasons.append("cer")
    if inter_asr_cer is not None and float(inter_asr_cer) > t_inter:
        reasons.append("inter_asr_cer")

    if reasons:
        return "hold", ",".join(reasons)
    return "review", ""


def segment_long_audio(
    y: np.ndarray,
    sr: int = 16000,
    min_s: float = 2.0,
    max_s: float = 14.0,
    margin_ms: int = 160,
    min_silence_ms: int = 300,
) -> list[dict[str, Any]]:
    """Slice long studio audio at natural pauses while preserving chronological metadata."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        return []
    total_s = len(arr) / sr
    if total_s < min_s:
        return []

    frame_len = max(1, int(0.025 * sr))
    hop_len = max(1, int(0.010 * sr))
    rms = _frame_rms(arr, frame_len=frame_len, hop_len=hop_len)
    if len(rms) == 0:
        return []
    q90 = float(np.percentile(rms, 90))
    q10 = float(np.percentile(rms, 10))
    if q90 < 1e-4:
        return []
    thresh = max(0.005, q10 + 0.12 * (q90 - q10))
    voiced = rms > thresh

    # Group contiguous voiced regions bridged by gaps shorter than min_silence_ms
    min_sil_frames = max(1, int(min_silence_ms / 10))
    regions: list[tuple[int, int]] = []
    start = None
    last_voiced = None
    for idx, flag in enumerate(voiced):
        if flag:
            if start is None:
                start = idx
            last_voiced = idx
        elif start is not None and last_voiced is not None and (idx - last_voiced) >= min_sil_frames:
            regions.append((start, last_voiced + 1))
            start = None
            last_voiced = None
    if start is not None and last_voiced is not None:
        regions.append((start, last_voiced + 1))

    if not regions:
        return []

    # Merge short adjacent regions up to max_s, splitting oversized regions at local energy minima
    min_frames = int(min_s * sr / hop_len)
    max_frames = int(max_s * sr / hop_len)

    def split_oversized(a: int, b: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        cur = a
        while b - cur > max_frames:
            search_lo = cur + max(min_frames, int(0.5 * max_frames))
            search_hi = min(b - min_frames // 2, cur + max_frames)
            if search_hi <= search_lo:
                cut = cur + max_frames
            else:
                local = rms[search_lo:search_hi]
                cut = search_lo + int(np.argmin(local))
            out.append((cur, cut))
            cur = cut
        if b - cur > 0:
            out.append((cur, b))
        return out

    normalized_regions: list[tuple[int, int]] = []
    for a, b in regions:
        normalized_regions.extend(split_oversized(a, b))

    merged: list[tuple[int, int]] = []
    for a, b in normalized_regions:
        if merged and (b - merged[-1][0]) <= max_frames and (
            (merged[-1][1] - merged[-1][0]) < min_frames or (b - a) < min_frames
        ):
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    margin_samples = int(margin_ms * sr / 1000)
    segments: list[dict[str, Any]] = []
    seg_idx = 0
    for a, b in merged:
        s0 = max(0, a * hop_len - margin_samples)
        s1 = min(len(arr), b * hop_len + frame_len + margin_samples)
        dur = (s1 - s0) / sr
        if min_s <= dur <= max_s + 2.0 * (margin_ms / 1000.0) + 0.05:
            segments.append({
                "segment_idx": seg_idx,
                "start_sec": round(s0 / sr, 4),
                "end_sec": round(s1 / sr, 4),
                "dur": round(dur, 4),
                "audio": arr[s0:s1].copy(),
            })
            seg_idx += 1
    return segments


def make_secondary_recognizer(model_id: str) -> Callable[[list[np.ndarray]], list[str]]:
    """Load an optional secondary Hugging Face ASR model for dual-STT consensus."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
        torch_dtype=dtype,
    )

    def transcribe(waves: list[np.ndarray]) -> list[str]:
        inputs = [{"raw": np.asarray(w, dtype=np.float32), "sampling_rate": 16000} for w in waves]
        out = pipe(inputs, batch_size=max(1, min(8, len(inputs))))
        if isinstance(out, dict):
            return [str(out.get("text", "")).strip()]
        return [str(x.get("text", "")).strip() for x in out]

    return transcribe


def _decode_audio_value(value: Any) -> tuple[np.ndarray, int]:
    """Decode HF datasets audio dict/bytes/path into mono float32 waveform and sample rate."""
    if isinstance(value, dict):
        if "array" in value and value["array"] is not None:
            arr = np.asarray(value["array"], dtype=np.float32)
            sr = int(value["sampling_rate"])
        elif value.get("bytes") is not None:
            arr, sr = sf.read(io.BytesIO(value["bytes"]), dtype="float32")
        elif value.get("path"):
            arr, sr = sf.read(value["path"], dtype="float32")
        else:
            raise ValueError("Unsupported audio dict payload")
    elif isinstance(value, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(value), dtype="float32")
    elif isinstance(value, (str, Path)):
        arr, sr = sf.read(str(value), dtype="float32")
    else:
        raise ValueError(f"Unsupported audio type: {type(value).__name__}")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return arr.astype(np.float32), int(sr)


def iter_source_items(args: argparse.Namespace) -> Iterable[dict[str, Any]]:
    """Yield standardized candidate dicts from the selected source mode."""
    mode = args.source
    if mode == "fleurs_fa":
        from datasets import load_dataset
        ds = load_dataset("google/fleurs", "fa_ir", split=args.hf_split or "train", streaming=True)
        for i, row in enumerate(ds):
            yield {
                "id": f"fleurs_fa:{row.get('id', i)}",
                "source": "fleurs_fa",
                "speaker": f"fleurs_fa:{row.get('gender', 'unk')}_{i}",
                "text": str(row.get("transcription") or row.get("raw_transcription") or "").strip(),
                "audio": row["audio"],
                "provenance": {"repo": "google/fleurs", "config": "fa_ir", "license": "CC-BY-4.0"},
                "long_form": False,
            }
    elif mode == "cv24_fa":
        from datasets import load_dataset
        repo = args.hf_repo or "Reza2kn/commonvoice-24-fa"
        ds = load_dataset(repo, split=args.hf_split or "train", streaming=True)
        for i, row in enumerate(ds):
            spk = row.get("client_id") or row.get("speaker_id") or f"unk_{i}"
            uid = row.get("path") or row.get("id") or i
            yield {
                "id": f"cv24_fa:{uid}",
                "source": "cv24_fa",
                "speaker": f"cv24_fa:{spk}",
                "text": str(row.get("sentence") or row.get("text") or "").strip(),
                "audio": row["audio"],
                "provenance": {"repo": repo, "license": "CC0-1.0"},
                "long_form": False,
            }
    elif mode == "hf_generic":
        if not args.hf_repo:
            raise ValueError("--hf-repo is required for --source hf_generic")
        from datasets import load_dataset
        kwargs = {"split": args.hf_split or "train", "streaming": True}
        if args.hf_config:
            ds = load_dataset(args.hf_repo, args.hf_config, **kwargs)
        else:
            ds = load_dataset(args.hf_repo, **kwargs)
        audio_col = args.audio_col or "audio"
        text_col = args.text_col or "text"
        speaker_col = args.speaker_col
        for i, row in enumerate(ds):
            spk = row.get(speaker_col) if speaker_col else None
            yield {
                "id": f"hf:{args.hf_repo}:{row.get('id', i)}",
                "source": args.source_tag or args.hf_repo.replace("/", "_"),
                "speaker": f"{args.source_tag or 'hf'}:{spk}" if spk is not None else "",
                "text": str(row.get(text_col, "")).strip() if text_col in row else "",
                "audio": row[audio_col],
                "provenance": {"repo": args.hf_repo, "config": args.hf_config, "split": args.hf_split},
                "long_form": bool(args.segment_long),
            }
    elif mode == "local_dir":
        if not args.input_dir:
            raise ValueError("--input-dir is required for --source local_dir")
        root = Path(args.input_dir)
        exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
        for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in exts):
            yield {
                "id": f"local:{path.stem}",
                "source": args.source_tag or "local_studio",
                "speaker": args.source_tag or f"local:{path.parent.name}",
                "text": "",
                "audio": str(path),
                "provenance": {"path": str(path)},
                "long_form": True,
            }
    elif mode == "url_manifest":
        if not args.url_manifest:
            raise ValueError("--url-manifest is required for --source url_manifest")
        with tempfile.TemporaryDirectory(prefix="harvester_dl_") as tmp:
            for row in entries(Path(args.url_manifest)):
                url = row["url"]
                uid = row.get("id") or fingerprint(url)
                dest = Path(tmp) / f"{uid}{Path(url.split('?')[0]).suffix or '.wav'}"
                urllib.request.urlretrieve(url, dest)
                yield {
                    "id": str(uid),
                    "source": row.get("source") or args.source_tag or "url_studio",
                    "speaker": str(row.get("speaker") or ""),
                    "text": str(row.get("text") or "").strip(),
                    "audio": str(dest),
                    "provenance": {"url": url, "license": row.get("license", "VERIFY")},
                    "long_form": bool(row.get("long_form", True)),
                }
    else:
        raise ValueError(f"Unsupported --source: {mode}")


def build_blind_and_summary(
    out_dir: Path,
    all_rows: list[dict[str, Any]],
    blind_items: list[tuple[dict[str, Any], np.ndarray]],
    meta: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Write review_queue.jsonl (approved=False), blind WAVs, listening.csv, and summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_dir = out_dir / "blind"
    blind_dir.mkdir(exist_ok=True)

    review_rows = [r for r in all_rows if r["status"] == "review"]
    for r in all_rows:
        if r.get("approved") is not False:
            raise ValueError("Quarantine violation: approved must be False for all staged items")

    write_rows(out_dir / "all_scores.jsonl", all_rows)
    write_rows(out_dir / "review_queue.jsonl", review_rows)

    rng = random.Random(seed)
    chosen = list(blind_items)
    rng.shuffle(chosen)
    chosen = chosen[:200]
    key_rows = []
    with (out_dir / "listening.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "reference_text", "verdict", "notes"])
        for row, wav in chosen:
            fname = f"{fingerprint(VERSION + row['id'])}.wav"
            sf.write(blind_dir / fname, wav, 16000, subtype="PCM_16")
            text = str(row.get("text", ""))
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            writer.writerow([f"blind/{fname}", text, "", ""])
            key_rows.append(dict(row, blind_file=f"blind/{fname}"))
    write_rows(out_dir / "listening_key.jsonl", key_rows)

    summary = {
        **meta,
        "version": VERSION,
        "asr_model": ASR,
        "asr_revision": ASR_REV,
        "vae_revision": VAE_REV,
        "baseline_snapshot": SNAPSHOT,
        "processed_clips": len(all_rows),
        "review_clips": len(review_rows),
        "review_hours": round(sum(float(r.get("dur", 0.0)) for r in review_rows) / 3600.0, 4),
        "held_clips": len(all_rows) - len(review_rows),
        "approved": 0,
        "approved_hours": 0.0,
        "hold_reasons": dict(
            Counter(reason for r in all_rows for reason in str(r.get("reason", "")).split(",") if reason)
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def zip_bundle(out_dir: Path, archive_path: Path) -> Path:
    tmp = archive_path.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for f in sorted(out_dir.rglob("*")):
            rel = f.relative_to(out_dir)
            if f.is_file() and not f.is_symlink() and not any(k.startswith(".") for k in rel.parts):
                z.write(f, str(rel))
    tmp.replace(archive_path)
    return archive_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from huggingface_hub import hf_hub_download
    from data.extract_latents import classify_speed, resample_16k, trim_silence
    from nimruz_tts.vae_encoder import AudioVAEV2Encoder

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU on Kaggle/pod before running studio_harvester.")

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_hashes = load_frozen_validation_hashes(Path(args.frozen_validation) if args.frozen_validation else None)
    exclude_keys = load_exclude_text_keys([Path(p) for p in (args.exclude_texts or [])])

    primary_asr = make_recognizer()
    secondary_asr = make_secondary_recognizer(args.secondary_asr) if args.secondary_asr else None
    vae_ckpt = hf_hub_download("openbmb/VoxCPM2", "audiovae.pth", revision=VAE_REV, token=False)
    vae = AudioVAEV2Encoder.from_checkpoint(vae_ckpt, device="cuda")

    all_rows: list[dict[str, Any]] = []
    blind_items: list[tuple[dict[str, Any], np.ndarray]] = []
    payload: list[dict[str, Any]] = []
    kept_seconds = 0.0
    max_seconds = args.max_hours * 3600.0
    pending: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]] = []
    seen_texts: set[str] = set()
    t0 = time.monotonic()

    def flush() -> None:
        nonlocal kept_seconds
        if not pending:
            return
        waves = [w for _, w, _ in pending]
        p_texts = primary_asr(waves)
        s_texts = secondary_asr(waves) if secondary_asr is not None else [None] * len(waves)
        passed: list[tuple[dict[str, Any], np.ndarray]] = []
        for (item, wav, metrics), p_txt, s_txt in zip(pending, p_texts, s_texts, strict=True):
            ref_txt = item["text"]
            final_text = ref_txt if ref_txt else p_txt
            final_norm = normalize_for_tts(final_text, expand_numbers=True, keep_harakat=True) if final_text else ""
            excl = is_excluded_text(final_norm, frozen_hashes, exclude_keys) if final_norm else "empty_text"
            if excl is None:
                dk = text_dedup_key(final_norm)
                if dk in seen_texts:
                    excl = "duplicate_text"
                else:
                    seen_texts.add(dk)

            cer_val: float | None = None
            wer_val: float | None = None
            inter_cer: float | None = None
            if ref_txt:
                wer_val, cer_val = wer_cer(ref_txt, p_txt)
            if s_txt is not None:
                _, inter_cer = wer_cer(p_txt, s_txt)

            if excl is not None:
                status, reason = "hold", excl
            else:
                status, reason = classify_studio(
                    metrics,
                    cer=cer_val,
                    inter_asr_cer=inter_cer,
                    strict=bool(args.strict),
                )

            rec = {
                "id": item["id"],
                "source": item["source"],
                "speaker": item["speaker"],
                "text": final_norm,
                "text_hash": fingerprint(final_norm) if final_norm else "",
                "primary_asr": p_txt,
                "secondary_asr": s_txt,
                "dur": round(len(wav) / 16000.0, 4),
                "wer": round(wer_val, 4) if wer_val is not None else None,
                "cer": round(cer_val, 4) if cer_val is not None else None,
                "inter_asr_cer": round(inter_cer, 4) if inter_cer is not None else None,
                "status": status,
                "reason": reason,
                "approved": False,
                "provenance": item["provenance"],
                "version": VERSION,
                **metrics,
            }
            all_rows.append(rec)
            if status == "review":
                passed.append((rec, wav))
                kept_seconds += rec["dur"]
                if len(blind_items) < 200 and random.Random(rec["text_hash"]).random() < 0.08:
                    blind_items.append((rec, wav.copy()))
        pending.clear()

        for i in range(0, len(passed), 4):
            grp = passed[i:i + 4]
            latents = encode_batch(vae, [w for _, w in grp])
            for (rec, _), z in zip(grp, latents, strict=True):
                cps = round(len(rec["text"].replace(" ", "")) / max(rec["dur"], 0.1), 2)
                rec.update(idx=len(payload), n_patches=len(z), cps=cps)
                payload.append({
                    "id": rec["id"],
                    "source": rec["source"],
                    "speaker": rec["speaker"],
                    "lang": "fa",
                    "text": rec["text"],
                    "text_harakat": "",
                    "style": "normal",
                    "dur": rec["dur"],
                    "hnr": rec["hnr"],
                    "cps": cps,
                    "speed": classify_speed(cps),
                    "provenance": rec["provenance"],
                    "latents": z,
                })

    for item in iter_source_items(args):
        if kept_seconds >= max_seconds:
            break
        try:
            raw_x, sr = _decode_audio_value(item["audio"])
            clip_share = float(np.mean(np.abs(raw_x) >= 0.999))
            y16 = resample_16k(raw_x, sr)
        except Exception:
            all_rows.append({
                "id": item["id"],
                "source": item["source"],
                "speaker": item["speaker"],
                "text": item["text"],
                "dur": 0.0,
                "status": "hold",
                "reason": "decode_error",
                "approved": False,
                "provenance": item["provenance"],
                "version": VERSION,
            })
            continue

        chunks = (
            segment_long_audio(y16, sr=16000)
            if item.get("long_form")
            else [{"segment_idx": 0, "start_sec": 0.0, "end_sec": round(len(y16) / 16000.0, 4), "audio": trim_silence(y16, margin_ms=160)}]
        )
        for seg in chunks:
            w = seg["audio"]
            dur = len(w) / 16000.0
            if not 1.5 <= dur <= 18.0:
                continue
            peak = float(np.max(np.abs(w)))
            if peak < 0.01 or not np.isfinite(peak):
                continue
            if peak > 0.99:
                w = w * (0.95 / peak)
            seg_item = dict(
                item,
                id=f"{item['id']}#seg{seg['segment_idx']:04d}" if item.get("long_form") else item["id"],
                provenance=dict(
                    item["provenance"],
                    segment_idx=seg["segment_idx"],
                    start_sec=seg["start_sec"],
                    end_sec=seg["end_sec"],
                ),
            )
            metrics = studio_acoustics(w, sr=16000, raw_clip_share=clip_share)
            pending.append((seg_item, w, metrics))
            if len(pending) >= args.batch_size:
                flush()
                if len(all_rows) % 100 < args.batch_size:
                    elapsed = time.monotonic() - t0
                    print(
                        f"[harvester] seen={len(all_rows)} review_h={kept_seconds/3600:.2f}/{args.max_hours:.2f} "
                        f"elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )
                if kept_seconds >= max_seconds:
                    break
    flush()

    torch.save(payload, out_dir / "candidates.pt")
    summary = build_blind_and_summary(
        out_dir,
        all_rows,
        blind_items,
        meta={
            "source": args.source,
            "strict": bool(args.strict),
            "secondary_asr": args.secondary_asr or "",
            "max_hours": args.max_hours,
            "candidates_pt_sha256": sha256_file(out_dir / "candidates.pt"),
        },
    )
    archive = out_dir.parent / "pashmak_harvester_10.zip"
    zip_bundle(out_dir, archive)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Bundle written: {archive} ({sha256_file(archive)})")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, choices=["fleurs_fa", "cv24_fa", "hf_generic", "local_dir", "url_manifest"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-hours", type=float, default=10.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--secondary-asr", default="", help="Optional HF ASR model ID for dual-STT consensus")
    p.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--frozen-validation", default="", help="Path to validation_frozen.jsonl")
    p.add_argument("--exclude-texts", nargs="*", default=[], help="Paths to manifests/hashes to dedup against")
    p.add_argument("--hf-repo", default="")
    p.add_argument("--hf-config", default="")
    p.add_argument("--hf-split", default="train")
    p.add_argument("--audio-col", default="audio")
    p.add_argument("--text-col", default="text")
    p.add_argument("--speaker-col", default="")
    p.add_argument("--source-tag", default="")
    p.add_argument("--segment-long", action="store_true")
    p.add_argument("--input-dir", default="")
    p.add_argument("--url-manifest", default="")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
