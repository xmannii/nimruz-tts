"""Studio admission polish + AudioVAE V2 latent extraction for `xmanii/pashmak-podcast-studio`.

Pulls reviewed pure-studio batches from the private podcast dataset repo, applies strict
final QA polish (`tier_a_owned_clean`, zero denoiser, bottom/top 5% tail trim on
`asr_logprob` / `periodicity` / `fx_max`, zero `lead_breath_ms`, drops `<60s` outlier
speaker clusters, caps any single speaker `<= 15%`), encodes 48 kHz FLACs into compact
float16 25 Hz 64-dim AudioVAE V2 latent shards (~11.5 MB/hr), and optionally pushes
`shard_podcast_studio_*.pt` + `manifest_podcast_studio.jsonl` to private
`xmanii/nimruz-caramel2-latents`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch

from data.extract_latents import acoustic_metrics, classify_speed, resample_16k
from nimruz_tts.textnorm import normalize_for_tts
from nimruz_tts.vae_encoder import AudioVAEV2Encoder


def admit_podcast_rows(
    rows: Sequence[dict],
    *,
    tail_trim_pct: float = 5.0,
    max_lead_breath_ms: float = 0.0,
    min_dur: float = 1.5,
    max_dur: float = 18.0,
    min_speaker_sec: float = 60.0,
    max_speaker_share: float = 0.15,
    require_approved: bool = False,
) -> Tuple[List[dict], Dict[str, object]]:
    """Apply strict pure-studio admission & speaker balance rules deterministically."""
    drops: Counter = Counter()
    eligible: List[dict] = []

    for r in rows:
        if r.get("status") != "review":
            drops["not_review"] += 1
            continue
        if require_approved and r.get("approved") is not True:
            drops["not_approved"] += 1
            continue
        if r.get("license_tier") != "tier_a_owned_clean":
            drops["license_tier"] += 1
            continue
        if bool(r.get("denoised")):
            drops["denoised"] += 1
            continue
        dur = float(r.get("duration_sec") or 0.0)
        if dur < min_dur or dur > max_dur:
            drops["duration"] += 1
            continue
        text = str(r.get("text") or "").strip()
        if len(text) < 4:
            drops["short_text"] += 1
            continue
        eligible.append(r)

    if not eligible:
        return [], {"input_rows": len(rows), "admitted_rows": 0, "drops": dict(drops)}

    def _pct(key: str, q: float) -> Optional[float]:
        vals = [float(r[key]) for r in eligible if r.get(key) is not None]
        if not vals:
            return None
        return float(np.percentile(np.asarray(vals, dtype=np.float64), q))

    asr_thr = _pct("asr_logprob", tail_trim_pct) if tail_trim_pct > 0 else None
    per_thr = _pct("periodicity", tail_trim_pct) if tail_trim_pct > 0 else None
    fx_thr = _pct("fx_max", 100.0 - tail_trim_pct) if tail_trim_pct > 0 else None

    trimmed: List[dict] = []
    for r in eligible:
        if asr_thr is not None and r.get("asr_logprob") is not None and float(r["asr_logprob"]) < asr_thr:
            drops["asr_tail"] += 1
            continue
        if per_thr is not None and r.get("periodicity") is not None and float(r["periodicity"]) < per_thr:
            drops["periodicity_tail"] += 1
            continue
        if fx_thr is not None and r.get("fx_max") is not None and float(r["fx_max"]) > fx_thr:
            drops["fx_tail"] += 1
            continue
        if float(r.get("lead_breath_ms") or 0.0) > max_lead_breath_ms:
            drops["lead_breath"] += 1
            continue
        trimmed.append(r)

    # Drop tiny outlier speaker clusters (< min_speaker_sec) so every speaker has real ref coverage
    spk_dur: Counter = Counter()
    for r in trimmed:
        spk_dur[str(r.get("speaker_id") or "").strip()] += float(r.get("duration_sec") or 0.0)

    clustered: List[dict] = []
    for r in trimmed:
        spk = str(r.get("speaker_id") or "").strip()
        if not spk or spk_dur[spk] < min_speaker_sec:
            drops["small_speaker_cluster"] += 1
            continue
        clustered.append(r)

    # Enforce post-cap speaker share <= max_speaker_share (preserving consecutive recording runs)
    admitted = clustered
    if 0.0 < max_speaker_share < 1.0 and clustered:
        by_spk: Dict[str, List[dict]] = defaultdict(list)
        for r in clustered:
            by_spk[str(r["speaker_id"]).strip()].append(r)
        spk_secs = {s: sum(float(x["duration_sec"]) for x in rs) for s, rs in by_spk.items()}
        ordered_spks = sorted(spk_secs.items(), key=lambda kv: (-kv[1], kv[0]))

        capped: set[str] = set()
        uncapped_sum = sum(spk_secs.values())
        for spk, sec in ordered_spks:
            d = len(capped)
            denom = 1.0 - d * max_speaker_share
            if denom <= 1e-9:
                break
            thresh = max_speaker_share * uncapped_sum / denom
            if sec > thresh:
                capped.add(spk)
                uncapped_sum -= sec
            else:
                break

        if capped and len(capped) * max_speaker_share < 1.0 - 1e-9 and uncapped_sum > 0:
            cap_sec = max_speaker_share * uncapped_sum / (1.0 - len(capped) * max_speaker_share)
            kept_capped: List[dict] = []
            for spk, rs in by_spk.items():
                if spk not in capped:
                    kept_capped.extend(rs)
                    continue
                # Sort by recording_id, clip_index so keeping a prefix preserves consecutive pairs
                rs_sorted = sorted(
                    rs,
                    key=lambda x: (str(x.get("recording_id") or ""), int(x.get("clip_index") or 0), str(x.get("id") or "")),
                )
                acc = 0.0
                for x in rs_sorted:
                    d_sec = float(x["duration_sec"])
                    if acc + d_sec <= cap_sec:
                        kept_capped.append(x)
                        acc += d_sec
                    else:
                        drops["speaker_cap"] += 1
            admitted = kept_capped

    admitted.sort(key=lambda x: (str(x.get("batch") or ""), str(x.get("recording_id") or ""), int(x.get("clip_index") or 0), str(x.get("id") or "")))
    admitted_ids = {r["id"] for r in admitted}
    total_sec = sum(float(r["duration_sec"]) for r in admitted)
    final_spk_sec: Counter = Counter()
    gender_sec: Counter = Counter()
    pairs = 0
    for r in admitted:
        d = float(r["duration_sec"])
        final_spk_sec[str(r["speaker_id"])] += d
        gender_sec[str(r.get("gender") or "?")] += d
        if r.get("is_consecutive") and r.get("prev_id") in admitted_ids:
            pairs += 1

    max_share = (max(final_spk_sec.values()) / total_sec) if (total_sec > 0 and final_spk_sec) else 0.0
    report = {
        "input_rows": len(rows),
        "admitted_rows": len(admitted),
        "admitted_hours": round(total_sec / 3600.0, 4),
        "speakers_count": len(final_spk_sec),
        "max_speaker_share": round(max_share, 4),
        "gender_hours": {k: round(v / 3600.0, 3) for k, v in sorted(gender_sec.items())},
        "consecutive_pairs": pairs,
        "thresholds": {
            "asr_logprob_min": round(asr_thr, 5) if asr_thr is not None else None,
            "periodicity_min": round(per_thr, 5) if per_thr is not None else None,
            "fx_max_max": round(fx_thr, 5) if fx_thr is not None else None,
            "max_lead_breath_ms": max_lead_breath_ms,
            "min_speaker_sec": min_speaker_sec,
            "max_speaker_share": max_speaker_share,
        },
        "drops": dict(drops),
    }
    return admitted, report


def discover_batches(podcast_repo: str, token: Optional[str]) -> List[str]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(podcast_repo)
    batches = []
    for s in info.siblings:
        m = re.fullmatch(r"data/([^/]+)/metadata\.jsonl", s.rfilename)
        if m:
            batches.append(m.group(1))
    return sorted(batches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Admit pure-studio podcast batches and extract AudioVAE V2 latents")
    parser.add_argument("--podcast-repo", type=str, default="xmanii/pashmak-podcast-studio")
    parser.add_argument("--batches", type=str, default="", help="Comma-separated batch names (empty = all data/*/metadata.jsonl)")
    parser.add_argument("--audiovae", type=Path, required=True, help="Path to VoxCPM2 audiovae.pth")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/p4_podcast_raw"))
    parser.add_argument("--cleanup-audio", action="store_true", help="Delete downloaded FLACs after encoding each batch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--tail-trim-pct", type=float, default=5.0)
    parser.add_argument("--max-lead-breath-ms", type=float, default=0.0)
    parser.add_argument("--min-speaker-sec", type=float, default=60.0)
    parser.add_argument("--max-speaker-share", type=float, default=0.15)
    parser.add_argument("--require-approved", action="store_true")
    parser.add_argument("--push-to-hub", type=str, default="", help="Private HF latent dataset repo (e.g. xmanii/nimruz-caramel2-latents)")
    args = parser.parse_args()

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)

    batches = [b.strip() for b in args.batches.split(",") if b.strip()] or discover_batches(args.podcast_repo, token)
    if not batches:
        raise RuntimeError(f"No batches found in {args.podcast_repo}")
    print(f"[podcast_studio] Target batches: {batches}", flush=True)

    all_rows: List[dict] = []
    for batch in batches:
        meta_path = hf_hub_download(args.podcast_repo, f"data/{batch}/metadata.jsonl", repo_type="dataset", token=token)
        with Path(meta_path).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec["batch"] = batch
                    all_rows.append(rec)

    admitted, report = admit_podcast_rows(
        all_rows,
        tail_trim_pct=args.tail_trim_pct,
        max_lead_breath_ms=args.max_lead_breath_ms,
        min_speaker_sec=args.min_speaker_sec,
        max_speaker_share=args.max_speaker_share,
        require_approved=args.require_approved,
    )
    report["batches"] = batches
    report["podcast_repo"] = args.podcast_repo
    report_path = args.out_dir / "podcast_admission_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[podcast_studio] Admission report: {json.dumps(report, ensure_ascii=False)}", flush=True)
    if not admitted:
        raise RuntimeError("Zero clips passed pure-studio admission.")

    src_tag = "podcast_studio"
    manifest_path = args.out_dir / f"manifest_{src_tag}.jsonl"
    seen_ids: set[str] = set()
    shard_num = 0
    remote_files: set[str] = set()
    revision: Optional[str] = None
    api: Optional[HfApi] = None

    if args.push_to_hub:
        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        snap = api.dataset_info(args.push_to_hub)
        if not snap.private:
            raise RuntimeError("Refusing to upload latent shards to a public dataset repo")
        revision = snap.sha
        remote_files = {f.rfilename for f in snap.siblings}
        m_rel = f"manifest_{src_tag}.jsonl"
        if m_rel in remote_files:
            dl_m = hf_hub_download(args.push_to_hub, m_rel, repo_type="dataset", token=token)
            manifest_path.write_text(Path(dl_m).read_text(encoding="utf-8"), encoding="utf-8")
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen_ids.add(json.loads(line)["id"])
        existing_nums = [
            int(m.group(1))
            for f in remote_files
            if (m := re.fullmatch(rf"shard_{src_tag}_(\d+)\.pt", f))
        ]
        if existing_nums:
            shard_num = max(existing_nums) + 1
        if seen_ids:
            print(f"[podcast_studio] Resuming from HF Hub: {len(seen_ids)} clips already encoded, next shard={shard_num:05d}", flush=True)
    elif manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen_ids.add(json.loads(line)["id"])
        shard_num = len(sorted(args.out_dir.glob(f"shard_{src_tag}_*.pt")))

    todo = [r for r in admitted if r["id"] not in seen_ids]
    print(f"[podcast_studio] Encoding {len(todo)}/{len(admitted)} clips via AudioVAE V2 on {args.device}...", flush=True)
    if not todo:
        if args.push_to_hub and api is not None:
            api.upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo=report_path.name,
                repo_id=args.push_to_hub,
                repo_type="dataset",
            )
        print("[podcast_studio] Already complete — nothing to encode.", flush=True)
        return

    # Download FLACs per batch (fast bulk download, avoids per-file API throttling)
    todo_batches = sorted({r["batch"] for r in todo})
    for b in todo_batches:
        print(f"[podcast_studio] Downloading audio for batch {b}...", flush=True)
        snapshot_download(
            repo_id=args.podcast_repo,
            repo_type="dataset",
            allow_patterns=[f"data/{b}/**/*.flac"],
            local_dir=str(args.download_dir),
            token=token,
        )

    vae = AudioVAEV2Encoder.from_checkpoint(args.audiovae, device=args.device)
    buffer: List[dict] = []

    def flush_shard() -> None:
        nonlocal buffer, shard_num, revision
        if not buffer:
            return
        shard_name = f"shard_{src_tag}_{shard_num:05d}.pt"
        shard_path = args.out_dir / shard_name
        torch.save(buffer, shard_path)
        with manifest_path.open("a", encoding="utf-8") as mf:
            for row_i, item in enumerate(buffer):
                meta = {
                    "id": item["id"],
                    "shard": shard_name,
                    "idx": row_i,
                    "source": item["source"],
                    "speaker": item["speaker"],
                    "lang": item["lang"],
                    "style": item["style"],
                    "text": item["text"],
                    "text_harakat": item["text_harakat"],
                    "dur": item["dur"],
                    "n_patches": int(item["latents"].shape[0]),
                    "hnr": item["hnr"],
                    "cps": item["cps"],
                    "speed": item["speed"],
                }
                meta.update(item.get("provenance", {}))
                mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
        print(f"[podcast_studio] Wrote {shard_name} ({len(buffer)} clips, {shard_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        if args.push_to_hub and api is not None:
            res = api.create_commit(
                repo_id=args.push_to_hub,
                repo_type="dataset",
                parent_commit=revision,
                commit_message=f"Append {shard_name} (Pashmak-4 pure-studio podcast)",
                operations=[
                    CommitOperationAdd(path_in_repo=shard_path.name, path_or_fileobj=str(shard_path)),
                    CommitOperationAdd(path_in_repo=manifest_path.name, path_or_fileobj=str(manifest_path)),
                    CommitOperationAdd(path_in_repo=report_path.name, path_or_fileobj=str(report_path)),
                ],
            )
            revision = res.oid
            print(f"[podcast_studio] Committed {shard_name} at {revision}", flush=True)
        buffer = []
        shard_num += 1

    encoded = 0
    skipped_missing = 0
    for r in todo:
        rel = str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}")
        audio_file = args.download_dir / rel
        if not audio_file.exists():
            skipped_missing += 1
            continue
        wav, sr = sf.read(str(audio_file), dtype="float32")
        wav_16k = resample_16k(wav, sr)
        dur = len(wav_16k) / 16000.0
        if dur < 1.2 or dur > 19.0:
            continue
        peak = float(np.max(np.abs(wav_16k)))
        if peak < 0.01:
            continue
        if peak > 0.99:
            wav_16k = wav_16k * (0.95 / peak)

        text_clean = normalize_for_tts(str(r["text"]), lang="fa")
        if len(text_clean) < 4:
            continue
        cps = len(text_clean.replace(" ", "")) / max(dur, 0.5)
        metrics = acoustic_metrics(wav_16k, 16000)
        patches = vae.encode_patches(wav_16k).cpu().to(torch.float16).contiguous()

        buffer.append(
            {
                "id": str(r["id"]),
                "source": src_tag,
                "speaker": str(r["speaker_id"]),
                "lang": "fa",
                "style": "normal",
                "text": text_clean,
                "text_harakat": "",
                "dur": round(dur, 3),
                "hnr": round(metrics["hnr"], 4),
                "cps": round(cps, 2),
                "speed": classify_speed(cps),
                "provenance": {
                    "recording_id": str(r.get("recording_id") or ""),
                    "clip_index": int(r.get("clip_index") or 0),
                    "start_sec": float(r["start_sec"]) if r.get("start_sec") is not None else None,
                    "end_sec": float(r["end_sec"]) if r.get("end_sec") is not None else None,
                    "prev_id": str(r.get("prev_id") or ""),
                    "is_consecutive": bool(r.get("is_consecutive")),
                    "gender": str(r.get("gender") or ""),
                    "batch": str(r.get("batch") or ""),
                    "license_tier": str(r.get("license_tier") or ""),
                },
                "latents": patches,
            }
        )
        encoded += 1
        if len(buffer) >= args.shard_size:
            flush_shard()

    flush_shard()
    if args.cleanup_audio:
        for b in todo_batches:
            bdir = args.download_dir / "data" / b
            if bdir.exists():
                shutil.rmtree(bdir, ignore_errors=True)
    print(f"[podcast_studio] Done: encoded={encoded}, skipped_missing={skipped_missing}", flush=True)


if __name__ == "__main__":
    main()
