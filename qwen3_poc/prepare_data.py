"""Prepare clean, spike-filtered, 24 kHz raw-Persian studio data + 12Hz audio codes for Qwen3-TTS POC.

Reuses Nimruz's strict studio admission (`admit_podcast_rows`), adds our prosody-stability
anti-spike filter (`measure_prosody_stability`), applies onset click trimming (`trim_chunk_edges`),
attaches DeepSeek word-exact Persian punctuation (ZERO G2P!), pairs every clip with a *different*
clean reference clip from the same speaker, and encodes 24 kHz WAVs with `Qwen3-TTS-Tokenizer-12Hz`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf
import torch
from scipy import signal

from data.extract_podcast_studio import admit_podcast_rows, discover_batches, download_resolve_file
from nimruz_tts.api.audio import trim_chunk_edges
from nimruz_tts.textnorm import normalize_for_tts
from qwen3_poc.prosody_filter import apply_deepseek_punctuation, is_prosody_stable, measure_prosody_stability


def resample_24k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1).astype(np.float32)
    if orig_sr == 24000:
        return x
    g = math.gcd(int(orig_sr), 24000)
    return signal.resample_poly(x, 24000 // g, int(orig_sr) // g).astype(np.float32)


def select_speaker_refs(
    items: List[dict],
    *,
    min_ref_dur: float = 3.5,
    max_ref_dur: float = 8.5,
    refs_per_speaker: int = 3,
) -> Dict[str, List[dict]]:
    """Pick the cleanest, steadiest 3.5-8.5s reference clips per speaker."""
    by_spk: Dict[str, List[dict]] = defaultdict(list)
    for it in items:
        by_spk[it["speaker_id"]].append(it)

    refs: Dict[str, List[dict]] = {}
    for spk, spk_items in by_spk.items():
        in_band = [x for x in spk_items if min_ref_dur <= x["dur"] <= max_ref_dur]
        pool = in_band if len(in_band) >= 2 else spk_items
        # Lowest RMS spike + lowest F0 excursion + closest to 5.5s ideal ref length
        pool_sorted = sorted(
            pool,
            key=lambda x: (
                x["rms_range_db"] + 4.0 * x["f0_ratio"] + 0.35 * abs(x["dur"] - 5.5),
                x["id"],
            ),
        )
        refs[spk] = pool_sorted[: max(2, refs_per_speaker)]
    return refs


def assign_distinct_ref(item: dict, spk_refs: List[dict], idx: int) -> Optional[dict]:
    """Pick a reference clip from the same speaker guaranteed to have a different ID."""
    cands = [r for r in spk_refs if r["id"] != item["id"]]
    if not cands:
        return None
    return cands[idx % len(cands)]


def encode_12hz_codes(
    records: List[dict],
    *,
    tokenizer_model: str,
    device: str,
    batch_size: int = 32,
) -> List[dict]:
    """Encode 24 kHz WAV files into Qwen3-TTS-Tokenizer-12Hz discrete multi-codebook lists."""
    from qwen_tts import Qwen3TTSTokenizer

    print(f"[qwen3_poc] Loading {tokenizer_model} on {device}...", flush=True)
    tok = Qwen3TTSTokenizer.from_pretrained(tokenizer_model, device_map=device)

    out: List[dict] = []
    t0 = time.time()
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        paths = [r["audio"] for r in batch]
        enc = tok.encode(paths)
        codes_list = enc.audio_codes
        for rec, codes in zip(batch, codes_list):
            if isinstance(codes, torch.Tensor):
                arr = codes.detach().cpu().tolist()
            else:
                arr = np.asarray(codes).tolist()
            rec_out = dict(rec)
            rec_out["audio_codes"] = arr
            out.append(rec_out)
        done = min(start + batch_size, len(records))
        if done % (batch_size * 10) == 0 or done == len(records):
            rate = done / max(time.time() - t0, 1e-3)
            print(f"  [12Hz encode] {done:,}/{len(records):,} ({rate:.1f} clips/s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 24 kHz raw-Persian studio data + 12Hz codes for Qwen3-TTS POC")
    parser.add_argument("--podcast-repo", type=str, default="xmanii/pashmak-podcast-studio")
    parser.add_argument("--latents-repo", type=str, default="xmanii/nimruz-caramel2-latents")
    parser.add_argument("--batches", type=str, default="", help="Comma-separated batch names (empty = all)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/qwen3_poc_raw"))
    parser.add_argument("--tokenizer-model", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--max-clips", type=int, default=0, help="Optional cap for ultra-fast smoke test (0 = all)")
    parser.add_argument("--max-rms-range-db", type=float, default=13.5, help="Drop theatrical volume-spike clips above this dB range")
    parser.add_argument("--max-f0-ratio", type=float, default=1.75, help="Drop dramatic pitch-spike clips above this p95/p50 ratio")
    parser.add_argument("--val-speakers", type=int, default=2, help="Number of held-out validation speakers for zero-shot cloning eval")
    parser.add_argument("--val-in-spk-clips", type=int, default=80, help="Additional in-speaker validation clips")
    parser.add_argument("--skip-encode", action="store_true", help="Write clean 24k WAVs & JSONL without running 12Hz tokenizer")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out_dir / "wavs_24k"
    wav_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    batches = [b.strip() for b in args.batches.split(",") if b.strip()] or discover_batches(args.podcast_repo, token)
    print(f"[qwen3_poc] Target studio batches: {batches}", flush=True)

    # 1. Pull metadata + DeepSeek word-exact punctuation map
    all_rows: List[dict] = []
    for b in batches:
        meta_dest = args.download_dir / f"metadata_{b}.jsonl"
        ok = download_resolve_file(session, args.podcast_repo, f"data/{b}/metadata.jsonl", meta_dest, token=token)
        if not ok:
            raise FileNotFoundError(f"Missing data/{b}/metadata.jsonl in {args.podcast_repo}")
        with meta_dest.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec.setdefault("batch", b)
                    all_rows.append(rec)

    ds_punct_dest = args.download_dir / "podcast_studio_deepseek_punct.jsonl"
    ds_marks_by_id: Dict[str, Dict[str, str]] = {}
    if download_resolve_file(session, args.latents_repo, "podcast_studio_deepseek_punct.jsonl", ds_punct_dest, token=token):
        with ds_punct_dest.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("ok") and isinstance(rec.get("marks"), dict):
                        ds_marks_by_id[str(rec["id"])] = rec["marks"]
        print(f"[qwen3_poc] Loaded {len(ds_marks_by_id):,} DeepSeek punctuation maps", flush=True)

    # 2. Apply strict pure-studio admission (same firewall as Pashmak-4 Phase 2)
    admitted, admit_report = admit_podcast_rows(
        all_rows,
        tail_trim_pct=5.0,
        max_lead_breath_ms=0.0,
        min_dur=1.8,
        max_dur=15.0,
        min_speaker_sec=60.0,
        max_speaker_share=0.15,
    )
    if args.max_clips > 0:
        admitted = admitted[: args.max_clips]
    print(f"[qwen3_poc] Admitted {len(admitted):,} clips ({admit_report['admitted_hours']}h, {admit_report['speakers_count']} speakers)", flush=True)

    # 3. Download FLACs, trim onset clicks, resample to 24 kHz, and apply anti-spike prosody filter
    drop_counts: Counter = Counter()
    cleaned_items: List[dict] = []
    chunk_size = 512
    for c_start in range(0, len(admitted), chunk_size):
        chunk = admitted[c_start : c_start + chunk_size]
        pairs = [
            (
                str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
                args.download_dir / str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
            )
            for r in chunk
        ]
        with ThreadPoolExecutor(max_workers=args.download_workers) as ex:
            futs = [
                ex.submit(download_resolve_file, session, args.podcast_repo, rel, dest, token=token)
                for rel, dest in pairs
            ]
            for fut in futs:
                fut.result()

        for r, (_, flac_path) in zip(chunk, pairs):
            if not flac_path.exists():
                drop_counts["missing_flac"] += 1
                continue
            wav, sr = sf.read(str(flac_path), dtype="float32")
            flac_path.unlink(missing_ok=True)
            wav_24k = resample_24k(wav, sr)
            wav_24k = trim_chunk_edges(wav_24k, rate=24000, keep_lead_ms=18.0, keep_tail_ms=35.0, fade_ms=14.0)
            dur = len(wav_24k) / 24000.0
            if dur < 1.5 or dur > 15.5:
                drop_counts["dur_after_trim"] += 1
                continue
            peak = float(np.max(np.abs(wav_24k)))
            if peak < 0.01:
                drop_counts["silent"] += 1
                continue
            if peak > 0.98:
                wav_24k = wav_24k * (0.94 / peak)

            pstats = measure_prosody_stability(wav_24k, sr=24000)
            ok_prosody, reason = is_prosody_stable(
                pstats,
                max_rms_range_db=args.max_rms_range_db,
                max_f0_ratio=args.max_f0_ratio,
            )
            if not ok_prosody:
                drop_counts[reason] += 1
                continue

            # Raw Persian text + DeepSeek punctuation (ZERO G2P, ZERO <p:...> tags!)
            raw_norm = normalize_for_tts(str(r["text"]), expand_numbers=True, keep_harakat=True)
            raw_punct = apply_deepseek_punctuation(raw_norm, ds_marks_by_id.get(str(r["id"])))
            if len(raw_punct) < 5:
                drop_counts["short_text"] += 1
                continue

            cid = str(r["id"]).replace("/", "_")
            out_wav = (wav_dir / f"{cid}.wav").resolve()
            sf.write(str(out_wav), wav_24k, 24000, subtype="PCM_16")
            cleaned_items.append(
                {
                    "id": str(r["id"]),
                    "speaker_id": str(r["speaker_id"]),
                    "gender": str(r.get("gender") or "?"),
                    "audio": str(out_wav),
                    "text": raw_punct,
                    "dur": round(dur, 3),
                    "rms_range_db": pstats["rms_range_db"],
                    "f0_ratio": pstats["f0_ratio"],
                }
            )
        print(
            f"[qwen3_poc] Processed {min(c_start + chunk_size, len(admitted)):,}/{len(admitted):,} | "
            f"kept={len(cleaned_items):,} drops={dict(drop_counts)}",
            flush=True,
        )

    if len(cleaned_items) < 10:
        raise RuntimeError(f"Too few items survived filtering ({len(cleaned_items)}). Drops: {dict(drop_counts)}")

    # 4. Pair each clip with a distinct same-speaker reference clip
    spk_refs = select_speaker_refs(cleaned_items)
    paired: List[dict] = []
    for idx, it in enumerate(cleaned_items):
        ref = assign_distinct_ref(it, spk_refs.get(it["speaker_id"], []), idx)
        if ref is None:
            drop_counts["no_distinct_ref"] += 1
            continue
        paired.append(
            {
                "id": it["id"],
                "speaker_id": it["speaker_id"],
                "gender": it["gender"],
                "audio": it["audio"],
                "text": it["text"],
                "ref_audio": ref["audio"],
                "ref_text": ref["text"],
                "dur": it["dur"],
            }
        )

    # 5. Deterministic split: hold out 2 balanced speakers (1 M + 1 F if available) + in-speaker val clips
    spk_counts: Counter = Counter(x["speaker_id"] for x in paired)
    spk_gender = {x["speaker_id"]: x["gender"] for x in paired}
    mid_spks = [s for s, cnt in sorted(spk_counts.items(), key=lambda kv: kv[1]) if 20 <= cnt <= 200]
    val_spks: List[str] = []
    for want_g in ("F", "M"):
        for s in mid_spks:
            if s not in val_spks and spk_gender.get(s) == want_g and len(val_spks) < args.val_speakers:
                val_spks.append(s)
                break
    for s in mid_spks:
        if s not in val_spks and len(val_spks) < args.val_speakers:
            val_spks.append(s)
    val_spk_set = set(val_spks)

    heldout_val = [x for x in paired if x["speaker_id"] in val_spk_set]
    train_pool = [x for x in paired if x["speaker_id"] not in val_spk_set]
    # Stride-sample in-speaker val clips cleanly from train_pool
    n_in_val = min(args.val_in_spk_clips, max(1, len(train_pool) // 25))
    step = max(1, len(train_pool) // max(1, n_in_val))
    in_val_idx = set(range(0, len(train_pool), step)[:n_in_val])
    val_records = heldout_val + [x for i, x in enumerate(train_pool) if i in in_val_idx]
    train_records = [x for i, x in enumerate(train_pool) if i not in in_val_idx]

    # Save clean reference voices for eval (both held-out & in-domain M/F speakers)
    eval_refs: List[dict] = []
    for spk in val_spks:
        if spk in spk_refs and spk_refs[spk]:
            r0 = spk_refs[spk][0]
            eval_refs.append({
                "name": f"heldout_{r0['gender'].lower()}_{spk}",
                "speaker_id": spk,
                "split": "heldout",
                "ref_audio": r0["audio"],
                "ref_text": r0["text"],
            })
    # Also pick top 1 male + 1 female in-domain speaker refs
    top_train_spks = [s for s, _ in spk_counts.most_common() if s not in val_spk_set]
    for want_g in ("F", "M"):
        for s in top_train_spks:
            if spk_gender.get(s) == want_g and s in spk_refs and spk_refs[s]:
                r0 = spk_refs[s][0]
                eval_refs.append({
                    "name": f"indomain_{want_g.lower()}_{s}",
                    "speaker_id": s,
                    "split": "indomain",
                    "ref_audio": r0["audio"],
                    "ref_text": r0["text"],
                })
                break

    # 6. Encode 12Hz discrete audio codes
    if not args.skip_encode:
        train_records = encode_12hz_codes(
            train_records,
            tokenizer_model=args.tokenizer_model,
            device=args.device,
            batch_size=args.encode_batch_size,
        )
        val_records = encode_12hz_codes(
            val_records,
            tokenizer_model=args.tokenizer_model,
            device=args.device,
            batch_size=args.encode_batch_size,
        )

    train_path = args.out_dir / "train_codes.jsonl"
    val_path = args.out_dir / "val_codes.jsonl"
    refs_path = args.out_dir / "eval_refs.json"
    report_path = args.out_dir / "prep_report.json"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    refs_path.write_text(json.dumps(eval_refs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    train_hrs = sum(r["dur"] for r in train_records) / 3600.0
    val_hrs = sum(r["dur"] for r in val_records) / 3600.0
    report = {
        "batches": batches,
        "admit_report": admit_report,
        "prosody_drops": dict(drop_counts),
        "train_clips": len(train_records),
        "train_hours": round(train_hrs, 3),
        "val_clips": len(val_records),
        "val_hours": round(val_hrs, 3),
        "heldout_val_speakers": val_spks,
        "eval_refs": eval_refs,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[qwen3_poc] DONE! train={len(train_records):,} clips ({train_hrs:.2f}h) | "
        f"val={len(val_records):,} clips ({val_hrs:.2f}h) | eval_refs={len(eval_refs)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
