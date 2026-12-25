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
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import numpy as np
import requests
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


def parse_rate_limit_wait(headers: Dict[str, str], attempt: int) -> float:
    """Extract wait seconds from HF `RateLimit` or `Retry-After` headers with safe fallback."""
    lower = {k.lower(): str(v) for k, v in headers.items()}
    retry_after = lower.get("retry-after", "").strip()
    if retry_after.isdigit():
        return max(1.0, min(float(int(retry_after)) + 2.0, 320.0))
    rl = lower.get("ratelimit", "")
    m = re.search(r"\bt\s*=\s*(\d+)", rl)
    if m:
        return max(1.0, min(float(int(m.group(1))) + 2.0, 320.0))
    return float(min(15 * (2 ** min(attempt, 4)), 305))


def download_resolve_file(
    session: requests.Session,
    repo_id: str,
    rel_path: str,
    dest_path: Path,
    *,
    token: Optional[str],
    max_retries: int = 8,
) -> bool:
    """Download one dataset file via `/resolve/main/` (1 resolver req, 0 Xet API calls, 429-safe)."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quote(rel_path.lstrip('/'), safe='/')}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    for attempt in range(max_retries):
        try:
            with session.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as resp:
                if resp.status_code == 404:
                    return False
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = parse_rate_limit_wait(dict(resp.headers), attempt)
                    print(
                        f"[podcast_studio] HTTP {resp.status_code} on {rel_path}; sleeping {wait:.0f}s "
                        f"(attempt {attempt + 1}/{max_retries})",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
            tmp_path.replace(dest_path)
            return True
        except requests.RequestException as e:
            wait = min(10.0 * (attempt + 1), 60.0)
            print(
                f"[podcast_studio] Network error on {rel_path}: {e}; retrying in {wait:.0f}s "
                f"(attempt {attempt + 1}/{max_retries})",
                flush=True,
            )
            time.sleep(wait)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {rel_path} after {max_retries} attempts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Admit pure-studio podcast batches and extract AudioVAE V2 latents")
    parser.add_argument("--podcast-repo", type=str, default="xmanii/pashmak-podcast-studio")
    parser.add_argument("--batches", type=str, default="", help="Comma-separated batch names (empty = all data/*/metadata.jsonl)")
    parser.add_argument("--audiovae", type=Path, required=True, help="Path to VoxCPM2 audiovae.pth")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--download-dir", type=Path, default=Path("/tmp/p4_podcast_raw"))
    parser.add_argument("--cleanup-audio", action="store_true", help="Delete downloaded FLACs after encoding each shard")
    parser.add_argument("--download-workers", type=int, default=8, help="Concurrent HTTP /resolve/ download workers")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--tail-trim-pct", type=float, default=5.0)
    parser.add_argument("--max-lead-breath-ms", type=float, default=0.0)
    parser.add_argument("--min-speaker-sec", type=float, default=60.0)
    parser.add_argument("--max-speaker-share", type=float, default=0.15)
    parser.add_argument("--require-approved", action="store_true")
    parser.add_argument(
        "--source-tag",
        type=str,
        default="podcast_studio",
        help="Source & shard prefix name (default: podcast_studio; use podcast_studio_p2 for onset-cleaned + pause-aligned shards)",
    )
    parser.add_argument(
        "--clean-onset",
        action="store_true",
        help="Strip isolated pre-speech mouth clicks/pops & dead lead-in via trim_chunk_edges before AudioVAE V2 encoding",
    )
    parser.add_argument(
        "--align-pauses",
        action="store_true",
        help="Run Apache-2.0 Wav2Vec2 CTC + RMS silence alignment to insert real audio-verified '،' / '<p:500>' pauses",
    )
    parser.add_argument(
        "--aligner-model",
        type=str,
        default="jonatasgrosman/wav2vec2-large-xlsr-53-persian",
        help="Apache-2.0 Persian CTC model for --align-pauses",
    )
    parser.add_argument(
        "--punct-map",
        type=Path,
        default=None,
        help="Optional DeepSeek word-exact punctuation JSONL (e.g. podcast_studio_deepseek_punct.jsonl) fused with --align-pauses",
    )
    parser.add_argument("--push-to-hub", type=str, default="", help="Private HF latent dataset repo (e.g. xmanii/nimruz-caramel2-latents)")
    args = parser.parse_args()

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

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

    src_tag = args.source_tag.strip() or "podcast_studio"
    report["source_tag"] = src_tag
    report["clean_onset"] = bool(args.clean_onset)
    report["align_pauses"] = bool(args.align_pauses)
    report_path = args.out_dir / (
        "podcast_admission_report.json" if src_tag == "podcast_studio" else f"{src_tag}_admission_report.json"
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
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

    # Stream-download only admitted FLACs in shard-sized chunks via /resolve/main/
    # (uses HF's 5,000 req/5min resolver bucket with 0 Xet API calls and 429-safe backoff).
    vae = AudioVAEV2Encoder.from_checkpoint(args.audiovae, device=args.device)
    aligner = None
    if args.align_pauses:
        from data.audio_pause_align import PersianAudioPauseAligner

        print(f"[{src_tag}] Loading Apache-2.0 CTC pause aligner ({args.aligner_model}) on {args.device}...", flush=True)
        aligner = PersianAudioPauseAligner(model_id=args.aligner_model, device=args.device)
    if args.clean_onset:
        from nimruz_tts.api.audio import trim_chunk_edges
    else:
        trim_chunk_edges = None  # type: ignore[assignment]
    deepseek_punct_by_id: Dict[str, Dict[str, str]] = {}
    if args.punct_map is not None and args.punct_map.exists():
        with args.punct_map.open(encoding="utf-8") as pf:
            for line in pf:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("ok") and isinstance(rec.get("marks"), dict):
                        deepseek_punct_by_id[str(rec["id"])] = rec["marks"]
        print(f"[{src_tag}] Loaded {len(deepseek_punct_by_id):,} DeepSeek punctuation maps from {args.punct_map}", flush=True)
    pause_totals: Counter = Counter()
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
            for attempt in range(6):
                try:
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
                    break
                except Exception as e:
                    if "429" in str(e) and attempt < 5:
                        wait = 60 * (attempt + 1)
                        print(f"[podcast_studio] Hub commit 429; sleeping {wait}s...", flush=True)
                        time.sleep(wait)
                    else:
                        raise
        buffer = []
        shard_num += 1

    from requests.adapters import HTTPAdapter

    dl_workers = max(1, int(args.download_workers))
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=dl_workers * 2, pool_maxsize=dl_workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    encoded = 0
    skipped_missing = 0
    chunk_size = max(1, int(args.shard_size))
    total_chunks = (len(todo) + chunk_size - 1) // chunk_size

    try:
        for chunk_idx in range(total_chunks):
            chunk = todo[chunk_idx * chunk_size : (chunk_idx + 1) * chunk_size]
            pairs = [
                (
                    str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
                    args.download_dir / str(r.get("audio_path") or f"data/{r['batch']}/{r['file_name']}"),
                )
                for r in chunk
            ]
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=dl_workers) as ex:
                futs = [
                    ex.submit(
                        download_resolve_file,
                        session,
                        args.podcast_repo,
                        rel,
                        dest,
                        token=token,
                    )
                    for rel, dest in pairs
                ]
                for f in futs:
                    f.result()
            print(
                f"[podcast_studio] Chunk {chunk_idx + 1}/{total_chunks}: "
                f"downloaded {len(chunk)} FLACs in {time.time() - t0:.1f}s",
                flush=True,
            )

            for r, (_, audio_file) in zip(chunk, pairs):
                if not audio_file.exists():
                    skipped_missing += 1
                    continue
                wav, sr = sf.read(str(audio_file), dtype="float32")
                if args.cleanup_audio:
                    audio_file.unlink(missing_ok=True)
                wav_16k = resample_16k(wav, sr)
                if trim_chunk_edges is not None:
                    wav_16k = trim_chunk_edges(
                        wav_16k,
                        rate=16000,
                        keep_lead_ms=18.0,
                        keep_tail_ms=35.0,
                        fade_ms=14.0,
                    )
                dur = len(wav_16k) / 16000.0
                if dur < 1.2 or dur > 19.0:
                    continue
                peak = float(np.max(np.abs(wav_16k)))
                if peak < 0.01:
                    continue
                if peak > 0.99:
                    wav_16k = wav_16k * (0.95 / peak)

                text_clean = normalize_for_tts(str(r["text"]), expand_numbers=True, keep_harakat=True)
                if len(text_clean) < 4:
                    continue
                if aligner is not None:
                    ds_marks = deepseek_punct_by_id.get(str(r["id"]))
                    text_clean, pstats = aligner.align_and_annotate(
                        wav_16k, text_clean, sr=16000, deepseek_marks=ds_marks
                    )
                    pause_totals["aligned"] += int(pstats.get("aligned", 0))
                    pause_totals["commas"] += int(pstats.get("commas", 0))
                    pause_totals["p200"] += int(pstats.get("p200", 0))
                    pause_totals["p500"] += int(pstats.get("p500", 0))
                    pause_totals["sent_ends"] += int(pstats.get("sent_ends", 0))
                    if ds_marks is not None:
                        pause_totals["deepseek_fused"] += 1
                    if encoded < 8:
                        print(f"  [align sample {encoded + 1}] {text_clean[:160]}", flush=True)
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
    finally:
        session.close()
        if args.cleanup_audio:
            shutil.rmtree(args.download_dir / "data", ignore_errors=True)
    report["completed"] = True
    report["encoded_rows"] = len(seen_ids) + encoded
    report["skipped_missing"] = skipped_missing
    report["pause_stats"] = dict(pause_totals)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.push_to_hub and api is not None:
        api.upload_file(
            path_or_fileobj=str(report_path),
            path_in_repo=report_path.name,
            repo_id=args.push_to_hub,
            repo_type="dataset",
            commit_message=f"Mark {src_tag} extraction complete ({report['encoded_rows']} clips)",
        )
    print(
        f"[{src_tag}] Done: encoded={encoded}, skipped_missing={skipped_missing}, pause_stats={dict(pause_totals)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
