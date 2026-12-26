"""Multi-corpus raw-Persian 24 kHz + 12Hz prep for Qwen3-TTS Research Run #1 (Exp1).

Combines 3 strictly commercially clean (Owned + CC0-1.0) Iranian Persian corpora:
  1. `podcast_studio` (`xmanii/pashmak-podcast-studio`, owned studio + DeepSeek punctuation)
  2. `mana` (`MahtaFetrat/Mana-TTS`, CC0-1.0, parts 001..069 ONLY; 070..077 strictly held out)
  3. `neyshekar` (`sananazari/Neyshekar`, CC0-1.0, diverse multi-speaker Iranian Persian)

Disk-lean streaming design:
  - Streams each corpus, trims onset clicks (`trim_chunk_edges`), applies anti-spike
    prosody filtering (`measure_prosody_stability`) + HNR floor on Neyshekar, encodes
    24 kHz audio straight to 12.5 Hz discrete codes on GPU, keeps ONLY up to 3 clean
    reference WAVs per speaker (~150 MB total!), and deletes non-ref target audio
    immediately so 80h+ fits easily on a 50 GB Vast.ai pod.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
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

from data.extract_latents import acoustic_metrics, iter_hf_parquets
from data.extract_podcast_studio import admit_podcast_rows, discover_batches, download_resolve_file
from nimruz_tts.api.audio import trim_chunk_edges
from nimruz_tts.textnorm import normalize_for_tts
from qwen3_poc.prepare_data import resample_24k
from qwen3_poc.prosody_filter import apply_deepseek_punctuation, is_prosody_stable, measure_prosody_stability

_HAS_PERSIAN_RE = re.compile(r"[\u0600-\u06FF]")


def _clean_and_score_wav(
    wav: np.ndarray,
    sr: int,
    *,
    max_rms_range_db: float,
    max_f0_ratio: float,
    min_hnr: float = 0.0,
) -> Tuple[Optional[np.ndarray], Optional[dict], str]:
    wav_24k = resample_24k(wav, sr)
    wav_24k = trim_chunk_edges(wav_24k, rate=24000, keep_lead_ms=18.0, keep_tail_ms=35.0, fade_ms=14.0)
    dur = len(wav_24k) / 24000.0
    if dur < 1.5 or dur > 15.5:
        return None, None, "dur_after_trim"
    peak = float(np.max(np.abs(wav_24k)))
    if peak < 0.01:
        return None, None, "silent"
    if peak > 0.98:
        wav_24k = wav_24k * (0.94 / peak)

    pstats = measure_prosody_stability(wav_24k, sr=24000)
    ok_p, reason = is_prosody_stable(
        pstats,
        max_rms_range_db=max_rms_range_db,
        max_f0_ratio=max_f0_ratio,
    )
    if not ok_p:
        return None, None, reason

    if min_hnr > 0.0:
        wav16 = signal.resample_poly(wav_24k, 2, 3).astype(np.float32)
        hnr = float(acoustic_metrics(wav16, 16000)["hnr"])
        if hnr < min_hnr:
            return None, None, "low_hnr"
        pstats["hnr"] = round(hnr, 3)

    pstats["dur"] = round(dur, 3)
    return wav_24k, pstats, "ok"


class Streaming12HzEncoder:
    """Batch-encodes 24 kHz numpy arrays via Qwen3-TTS-Tokenizer-12Hz using short-lived temp WAVs."""

    def __init__(self, tokenizer_model: str, device: str, batch_size: int = 32) -> None:
        from qwen_tts import Qwen3TTSTokenizer

        print(f"[multicorpus] Loading {tokenizer_model} on {device}...", flush=True)
        self.tok = Qwen3TTSTokenizer.from_pretrained(tokenizer_model, device_map=device)
        self.batch_size = int(batch_size)
        self._buf_meta: List[dict] = []
        self._buf_wavs: List[np.ndarray] = []
        self.encoded_count = 0
        self.t0 = time.time()

    def push(self, meta: dict, wav_24k: np.ndarray, out_records: List[dict]) -> None:
        self._buf_meta.append(meta)
        self._buf_wavs.append(wav_24k)
        if len(self._buf_meta) >= self.batch_size:
            self.flush(out_records)

    def flush(self, out_records: List[dict]) -> None:
        if not self._buf_meta:
            return
        with tempfile.TemporaryDirectory(prefix="q3_enc_") as tmp:
            paths: List[str] = []
            for i, w in enumerate(self._buf_wavs):
                p = os.path.join(tmp, f"{i:03d}.wav")
                sf.write(p, w, 24000, subtype="PCM_16")
                paths.append(p)
            enc = self.tok.encode(paths)
            for meta, codes in zip(self._buf_meta, enc.audio_codes):
                arr = codes.detach().cpu().tolist() if isinstance(codes, torch.Tensor) else np.asarray(codes).tolist()
                rec = dict(meta)
                rec["audio_codes"] = arr
                out_records.append(rec)
        self.encoded_count += len(self._buf_meta)
        if self.encoded_count % (self.batch_size * 25) == 0:
            rate = self.encoded_count / max(time.time() - self.t0, 1e-3)
            print(f"  [12Hz stream] encoded {self.encoded_count:,} clips ({rate:.1f} clips/s)", flush=True)
        self._buf_meta.clear()
        self._buf_wavs.clear()


class SpeakerRefBank:
    """Keeps up to `max_refs` cleanest 3.5-8.5s 24 kHz WAVs per speaker on disk."""

    def __init__(self, ref_dir: Path, max_refs: int = 3) -> None:
        self.ref_dir = ref_dir
        self.ref_dir.mkdir(parents=True, exist_ok=True)
        self.max_refs = int(max_refs)
        # speaker_id -> list of (score, clip_id, wav_path_str, text, dur, gender)
        self.bank: Dict[str, List[Tuple[float, str, str, str, float, str]]] = defaultdict(list)

    def consider(self, speaker_id: str, clip_id: str, wav_24k: np.ndarray, text: str, pstats: dict, gender: str = "?") -> None:
        dur = float(pstats["dur"])
        # Prefer 3.5-8.5s clips, but accept any clip if speaker has < 2 refs yet
        in_band = 3.5 <= dur <= 8.5
        score = float(pstats["rms_range_db"]) + 3.0 * float(pstats["f0_ratio"]) + 0.4 * abs(dur - 5.5)
        if not in_band:
            score += 50.0
        cur = self.bank[speaker_id]
        if len(cur) < self.max_refs or score < cur[-1][0]:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", clip_id)
            out_path = (self.ref_dir / f"{safe_id}.wav").resolve()
            sf.write(str(out_path), wav_24k, 24000, subtype="PCM_16")
            cur.append((score, clip_id, str(out_path), text, dur, gender))
            cur.sort(key=lambda x: x[0])
            while len(cur) > self.max_refs:
                _, _, old_p, _, _, _ = cur.pop()
                try:
                    Path(old_p).unlink(missing_ok=True)
                except OSError:
                    pass

    def assign(self, speaker_id: str, clip_id: str, idx: int) -> Optional[Tuple[str, str]]:
        refs = self.bank.get(speaker_id) or []
        cands = [r for r in refs if r[1] != clip_id]
        if not cands:
            return None
        chosen = cands[idx % len(cands)]
        return chosen[2], chosen[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ~75-85h multi-corpus Iranian Persian 12Hz codes for Qwen3-TTS Exp1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/qwen3_exp1_raw"))
    parser.add_argument("--podcast-repo", type=str, default="xmanii/pashmak-podcast-studio")
    parser.add_argument("--latents-repo", type=str, default="xmanii/nimruz-caramel2-latents")
    parser.add_argument("--mana-max-files", type=int, default=20, help="Number of Mana-TTS parquet parts (strictly within 001..069; ~1.5h/file -> ~30h)")
    parser.add_argument("--neyshekar-max-files", type=int, default=16, help="Number of Neyshekar train parquets (~2-2.5h/file -> ~35h; 0 = all)")
    parser.add_argument("--neyshekar-min-hnr", type=float, default=0.45, help="Acoustic cleanliness HNR floor for Neyshekar")
    parser.add_argument("--max-rms-range-db", type=float, default=12.0)
    parser.add_argument("--max-f0-ratio", type=float, default=2.6)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--encode-batch-size", type=int, default=32)
    parser.add_argument("--tokenizer-model", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)

    encoder = Streaming12HzEncoder(args.tokenizer_model, device=args.device, batch_size=args.encode_batch_size)
    ref_bank = SpeakerRefBank(args.out_dir / "refs_24k", max_refs=3)
    all_records: List[dict] = []
    drop_counts: Dict[str, Counter] = defaultdict(Counter)

    # =========================================================================
    # SOURCE 1: Pure-Studio Podcasts (xmanii/pashmak-podcast-studio + DeepSeek punct)
    # =========================================================================
    session = requests.Session()
    batches = discover_batches(args.podcast_repo, token)
    print(f"[multicorpus] [1/3] Podcast studio batches: {batches}", flush=True)
    pod_rows: List[dict] = []
    for b in batches:
        meta_dest = args.download_dir / f"metadata_{b}.jsonl"
        download_resolve_file(session, args.podcast_repo, f"data/{b}/metadata.jsonl", meta_dest, token=token)
        with meta_dest.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec.setdefault("batch", b)
                    pod_rows.append(rec)

    ds_dest = args.download_dir / "podcast_studio_deepseek_punct.jsonl"
    ds_marks: Dict[str, Dict[str, str]] = {}
    if download_resolve_file(session, args.latents_repo, "podcast_studio_deepseek_punct.jsonl", ds_dest, token=token):
        with ds_dest.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("ok") and isinstance(rec.get("marks"), dict):
                        ds_marks[str(rec["id"])] = rec["marks"]

    admitted_pod, pod_report = admit_podcast_rows(
        pod_rows,
        tail_trim_pct=5.0,
        max_lead_breath_ms=0.0,
        min_dur=1.8,
        max_dur=15.0,
        min_speaker_sec=60.0,
        max_speaker_share=0.15,
    )
    print(f"[multicorpus] Podcast admitted: {len(admitted_pod):,} ({pod_report['admitted_hours']}h, {pod_report['speakers_count']} spks)", flush=True)

    pod_count = 0
    for c_start in range(0, len(admitted_pod), 512):
        chunk = admitted_pod[c_start : c_start + 512]
        pairs = [
            (
                str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
                args.download_dir / str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
            )
            for r in chunk
        ]
        with ThreadPoolExecutor(max_workers=args.download_workers) as ex:
            for fut in [ex.submit(download_resolve_file, session, args.podcast_repo, rel, dst, token=token) for rel, dst in pairs]:
                fut.result()

        for r, (_, flac_p) in zip(chunk, pairs):
            if not flac_p.exists():
                drop_counts["podcast_studio"]["missing"] += 1
                continue
            wav, sr = sf.read(str(flac_p), dtype="float32")
            flac_p.unlink(missing_ok=True)
            wav_24k, pstats, reason = _clean_and_score_wav(
                wav, sr, max_rms_range_db=args.max_rms_range_db, max_f0_ratio=args.max_f0_ratio
            )
            if wav_24k is None or pstats is None:
                drop_counts["podcast_studio"][reason] += 1
                continue
            raw_norm = normalize_for_tts(str(r["text"]), expand_numbers=True, keep_harakat=True)
            text = apply_deepseek_punctuation(raw_norm, ds_marks.get(str(r["id"])))
            if len(text) < 5:
                drop_counts["podcast_studio"]["short_text"] += 1
                continue
            spk = str(r["speaker_id"])
            cid = f"pod:{r['id']}"
            gender = str(r.get("gender") or "?")
            ref_bank.consider(spk, cid, wav_24k, text, pstats, gender=gender)
            encoder.push(
                {
                    "id": cid,
                    "source": "podcast_studio",
                    "speaker_id": spk,
                    "gender": gender,
                    "audio": cid,
                    "text": text,
                    "dur": pstats["dur"],
                },
                wav_24k,
                all_records,
            )
            pod_count += 1
    encoder.flush(all_records)
    print(f"[multicorpus] [1/3] Podcast studio encoded: {pod_count:,} clips", flush=True)

    # =========================================================================
    # SOURCE 2: Mana-TTS (CC0-1.0, parts 001..069 strictly; formal/news/literary!)
    # =========================================================================
    if args.mana_max_files > 0:
        print(f"[multicorpus] [2/3] Streaming Mana-TTS (max {args.mana_max_files} parquet parts from 001..069)...", flush=True)
        mana_count = 0
        for row in iter_hf_parquets(
            "MahtaFetrat/Mana-TTS",
            ["dataset/dataset_part_0[0-6][0-9].parquet"],
            "mana",
            text_col="transcript",
            speaker_col=None,
            id_col="file name",
            sr_col="samplerate",
            token=token,
            max_files=args.mana_max_files,
        ):
            wav_24k, pstats, reason = _clean_and_score_wav(
                row["wav"], int(row["sr"]), max_rms_range_db=args.max_rms_range_db, max_f0_ratio=args.max_f0_ratio
            )
            if wav_24k is None or pstats is None:
                drop_counts["mana"][reason] += 1
                continue
            text = normalize_for_tts(str(row["text"]), expand_numbers=True, keep_harakat=True)
            if len(text) < 5 or not _HAS_PERSIAN_RE.search(text):
                drop_counts["mana"]["short_text"] += 1
                continue
            if text[-1] not in ".؟!…":
                text += "."
            spk = row["speaker"]
            cid = row["id"]
            ref_bank.consider(spk, cid, wav_24k, text, pstats, gender="F")
            encoder.push(
                {
                    "id": cid,
                    "source": "mana",
                    "speaker_id": spk,
                    "gender": "F",
                    "audio": cid,
                    "text": text,
                    "dur": pstats["dur"],
                },
                wav_24k,
                all_records,
            )
            mana_count += 1
        encoder.flush(all_records)
        print(f"[multicorpus] [2/3] Mana-TTS encoded: {mana_count:,} clips", flush=True)

    # =========================================================================
    # SOURCE 3: Neyshekar (CC0-1.0, multi-speaker Iranian Persian, HNR-filtered)
    # =========================================================================
    if args.neyshekar_max_files != -1:
        ney_max = None if args.neyshekar_max_files == 0 else args.neyshekar_max_files
        print(f"[multicorpus] [3/3] Streaming Neyshekar (max_files={ney_max}, min_hnr={args.neyshekar_min_hnr})...", flush=True)
        ney_count = 0
        for row in iter_hf_parquets(
            "sananazari/Neyshekar",
            ["data/train-*.parquet"],
            "neyshekar",
            text_col="text",
            speaker_col="speaker_id",
            id_col="id",
            token=token,
            max_files=ney_max,
        ):
            wav_24k, pstats, reason = _clean_and_score_wav(
                row["wav"],
                int(row["sr"]),
                max_rms_range_db=args.max_rms_range_db,
                max_f0_ratio=args.max_f0_ratio,
                min_hnr=args.neyshekar_min_hnr,
            )
            if wav_24k is None or pstats is None:
                drop_counts["neyshekar"][reason] += 1
                continue
            text = normalize_for_tts(str(row["text"]), expand_numbers=True, keep_harakat=True)
            if len(text) < 5 or not _HAS_PERSIAN_RE.search(text):
                drop_counts["neyshekar"]["short_text"] += 1
                continue
            if text[-1] not in ".؟!…":
                text += "."
            spk = row["speaker"]
            cid = row["id"]
            ref_bank.consider(spk, cid, wav_24k, text, pstats, gender="?")
            encoder.push(
                {
                    "id": cid,
                    "source": "neyshekar",
                    "speaker_id": spk,
                    "gender": "?",
                    "audio": cid,
                    "text": text,
                    "dur": pstats["dur"],
                },
                wav_24k,
                all_records,
            )
            ney_count += 1
        encoder.flush(all_records)
        print(f"[multicorpus] [3/3] Neyshekar encoded: {ney_count:,} clips", flush=True)

    # =========================================================================
    # PAIR DISTINCT SAME-SPEAKER REFS & BUILD SPLITS (exact held-out podcast spks!)
    # =========================================================================
    paired: List[dict] = []
    for idx, rec in enumerate(all_records):
        ref = ref_bank.assign(rec["speaker_id"], rec["id"], idx)
        if ref is None:
            drop_counts[rec["source"]]["no_distinct_ref"] += 1
            continue
        rec_out = dict(rec)
        rec_out["ref_audio"], rec_out["ref_text"] = ref
        paired.append(rec_out)

    # Hold out the EXACT same 2 balanced podcast speakers (`spk_f27`, `spk_m04` if present, else deterministic)
    pod_items = [x for x in paired if x["source"] == "podcast_studio"]
    pod_spk_counts = Counter(x["speaker_id"] for x in pod_items)
    pod_spk_gender = {x["speaker_id"]: x["gender"] for x in pod_items}
    preferred_val_spks = [s for s in ("pod:spk_f27", "pod:spk_m04") if s in pod_spk_counts]
    val_spks = list(preferred_val_spks)
    if len(val_spks) < 2:
        mid_spks = [s for s, cnt in sorted(pod_spk_counts.items(), key=lambda kv: kv[1]) if 20 <= cnt <= 200]
        for want_g in ("F", "M"):
            for s in mid_spks:
                if s not in val_spks and pod_spk_gender.get(s) == want_g and len(val_spks) < 2:
                    val_spks.append(s)
                    break
    val_spk_set = set(val_spks)

    heldout_val = [x for x in paired if x["speaker_id"] in val_spk_set]
    train_pool = [x for x in paired if x["speaker_id"] not in val_spk_set]

    # Add 40 in-speaker val clips from each source so val tracks formal + colloquial + multi-speaker
    val_ids = {x["id"] for x in heldout_val}
    by_src: Dict[str, List[dict]] = defaultdict(list)
    for x in train_pool:
        by_src[x["source"]].append(x)
    in_val: List[dict] = []
    for src, s_rows in by_src.items():
        k = min(40, max(1, len(s_rows) // 50))
        step = max(1, len(s_rows) // max(1, k))
        for i in range(0, len(s_rows), step):
            if len(in_val) >= 120:
                break
            in_val.append(s_rows[i])
            val_ids.add(s_rows[i]["id"])

    val_records = heldout_val + in_val
    train_records = [x for x in train_pool if x["id"] not in val_ids]
    studio_polish_records = [x for x in train_records if x["source"] in {"podcast_studio", "mana"}]

    # Eval reference bank (exact held-out F & M speakers first!)
    eval_refs: List[dict] = []
    for spk in val_spks:
        refs = ref_bank.bank.get(spk) or []
        if refs:
            r0 = refs[0]
            eval_refs.append({
                "name": f"heldout_{r0[5].lower()}_{spk}",
                "speaker_id": spk,
                "split": "heldout",
                "ref_audio": r0[2],
                "ref_text": r0[3],
            })

    def _write_jsonl(path: Path, rows: List[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(args.out_dir / "train_codes.jsonl", train_records)
    _write_jsonl(args.out_dir / "studio_polish_codes.jsonl", studio_polish_records)
    _write_jsonl(args.out_dir / "val_codes.jsonl", val_records)
    (args.out_dir / "eval_refs.json").write_text(json.dumps(eval_refs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    src_hours = defaultdict(float)
    src_clips = Counter()
    for r in train_records:
        src_hours[r["source"]] += float(r["dur"]) / 3600.0
        src_clips[r["source"]] += 1

    report = {
        "total_train_clips": len(train_records),
        "total_train_hours": round(sum(src_hours.values()), 3),
        "studio_polish_clips": len(studio_polish_records),
        "val_clips": len(val_records),
        "source_hours": {k: round(v, 3) for k, v in sorted(src_hours.items())},
        "source_clips": dict(src_clips),
        "unique_speakers": len({r["speaker_id"] for r in train_records}),
        "heldout_val_speakers": val_spks,
        "drops": {k: dict(v) for k, v in drop_counts.items()},
        "eval_refs": eval_refs,
    }
    (args.out_dir / "prep_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[multicorpus] ALL DONE! {json.dumps(report, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
