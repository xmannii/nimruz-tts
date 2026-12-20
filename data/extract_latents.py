"""Streaming, license-clean Persian TTS curation & AudioVAE V2 latent extraction.

Designed to stay well within Kaggle's 20 GB working disk by streaming/downloading
one parquet/shard at a time into /tmp, applying strict TTS acoustic filters,
extracting compact float16 25 Hz 64-dim latent patches (~11.5 MB / hour of audio!),
and optionally pushing finished shards to a private Hugging Face dataset repo.

Clean commercial sources only (CC0-1.0 / CC-BY-3.0 / Apache-2.0):
  - mana         : MahtaFetrat/Mana-TTS (CC0-1.0, parts 1-69 only; 70-77 held out)
  - neyshekar    : sananazari/Neyshekar (CC0-1.0, train split)
  - cv22_sidon   : sarulab-speech/commonvoice22_sidon (CC0-1.0, fa train/val, 48 kHz restored)
  - yodas2_sidon : sarulab-speech/yodas2_sidon (CC-BY-3.0, fa, 48 kHz restored)
  - nava_yt      : xmanii/Nava-Persian-ASR-v1 (youtube-agreement config, private HF_TOKEN)
  - local        : local folder with metadata.jsonl ({id, audio_path, text, speaker, style?})
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import tarfile
import tempfile
from math import gcd
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from nimruz_tts.textnorm import normalize_for_tts
from nimruz_tts.vae_encoder import AudioVAEV2Encoder

CARAMEL_STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}


def resample_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(16000, sr)
        wav = signal.resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    return wav


def trim_silence(wav: np.ndarray, sr: int = 16000, top_db: float = 35.0, margin_ms: float = 160.0) -> np.ndarray:
    """Trim leading/trailing silence while keeping a natural breath margin."""
    if len(wav) < int(0.4 * sr):
        return wav
    win = int(0.025 * sr)
    hop = int(0.010 * sr)
    n_f = (len(wav) - win) // hop + 1
    if n_f < 4:
        return wav
    frames = np.lib.stride_tricks.as_strided(wav, shape=(n_f, win), strides=(wav.strides[0] * hop, wav.strides[0]))
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    ref = float(np.percentile(rms, 95))
    if ref < 1e-4:
        return wav
    thresh = ref * (10.0 ** (-top_db / 20.0))
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return wav
    margin = int(margin_ms * sr / 1000.0)
    start = max(0, int(active[0]) * hop - margin)
    end = min(len(wav), int(active[-1]) * hop + win + margin)
    return wav[start:end]


def acoustic_metrics(wav_16k: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """Compute HNR, voiced share, RMS dB, and median F0 (Hz) for TTS filtering + tone tagging."""
    sos = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfilt(sos, wav_16k).astype(np.float32)
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 2048
    if len(band) < win * 4:
        return {"hnr": 0.0, "voiced_share": 0.0, "rms_db": -80.0, "f0_med": 0.0, "f0_iqr": 0.0}
    n_f = (len(band) - win) // hop + 1
    frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=(band.strides[0] * hop, band.strides[0]))
    frms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p90 = float(np.percentile(frms, 90)) + 1e-8
    voiced_mask = frms > max(0.008, 0.22 * p90)
    voiced_share = float(np.mean(voiced_mask))
    rms_db = float(20.0 * np.log10(float(np.sqrt(np.mean(wav_16k * wav_16k) + 1e-12))))

    voiced = frames[voiced_mask]
    if len(voiced) < 4:
        return {"hnr": 0.0, "voiced_share": voiced_share, "rms_db": rms_db, "f0_med": 0.0, "f0_iqr": 0.0}

    lag_lo, lag_hi = int(sr / 400), int(sr / 65)
    v = voiced - voiced.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(v, n=nfft, axis=1)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
    r_win = ac[:, lag_lo:lag_hi] / (ac[:, 0:1] + 1e-8)
    peaks = r_win.max(axis=1)
    lags = r_win.argmax(axis=1) + lag_lo
    good_f0 = sr / lags[peaks > 0.45] if np.any(peaks > 0.45) else np.array([0.0])
    return {
        "hnr": float(np.median(peaks)),
        "voiced_share": voiced_share,
        "rms_db": rms_db,
        "f0_med": float(np.median(good_f0)),
        "f0_iqr": float(np.percentile(good_f0, 75) - np.percentile(good_f0, 25)) if len(good_f0) > 4 else 0.0,
    }


def classify_speed(cps: float) -> str:
    """Bucket speaking rate (non-space chars/sec) for Pashmak-2.5 speed-conditioned training."""
    if cps < 10.5:
        return "slow"
    if cps > 15.5:
        return "fast"
    return "normal"


def infer_persian_style(text: str, metrics: Dict[str, float], dur: float) -> str:
    """Conservative heuristic prosody tagger mapping clear acoustic/text cues to Caramel-2 styles.

    Keeps ~80%+ clips as 'normal' so expressive style tags stay clean and high-precision.
    """
    cps = len(text.replace(" ", "")) / max(dur, 0.5)
    has_excl = "!" in text
    has_ellipsis = "..." in text or "…" in text

    if has_excl and metrics["rms_db"] > -15.0 and metrics["f0_iqr"] > 45.0:
        return "shout" if metrics["rms_db"] > -11.5 else "excited"
    if has_excl and metrics["f0_iqr"] > 30.0:
        return "happy"
    if has_ellipsis and cps < 11.5:
        return "thinking"
    if not has_excl and cps < 10.0 and metrics["f0_iqr"] < 20.0 and dur >= 4.0:
        return "serious"
    return "normal"


def _decode_audio_bytes(raw: bytes) -> Tuple[np.ndarray, int]:
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
    return wav, sr


def iter_local_dir(local_dir: Path) -> Iterator[dict]:
    meta_path = local_dir / "metadata.jsonl"
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        wav_path = Path(row["audio_path"])
        if not wav_path.is_absolute():
            wav_path = local_dir / wav_path
        wav, sr = sf.read(wav_path, dtype="float32")
        yield {
            "id": str(row["id"]),
            "source": row.get("source", "local"),
            "speaker": str(row.get("speaker", "local_0")),
            "text": row["text"],
            "text_harakat": row.get("text_harakat", ""),
            "style": row.get("style", ""),
            "lang": row.get("lang", "fa"),
            "wav": wav,
            "sr": sr,
        }


def iter_hf_parquets(
    repo_id: str,
    file_patterns: List[str],
    source_name: str,
    text_col: str,
    speaker_col: Optional[str],
    id_col: Optional[str],
    sr_col: Optional[str] = None,
    token: Optional[str] = None,
    max_files: int = 0,
    completed_files: Optional[set] = None,
    on_file_done=None,
) -> Iterator[dict]:
    """Stream one parquet file at a time into /tmp and delete immediately after reading."""
    import fnmatch
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    matched = sorted({f for pat in file_patterns for f in all_files if fnmatch.fnmatch(f, pat)})
    if max_files > 0:
        matched = matched[:max_files]
    done_set = completed_files or set()
    pending = [f for f in matched if f not in done_set]
    print(f"[{source_name}] Matched {len(matched)} parquet files in {repo_id} ({len(matched) - len(pending)} already done, {len(pending)} remaining)", flush=True)

    for rel in pending:
        with tempfile.TemporaryDirectory(prefix="nimruz_pq_") as tmp:
            local_pq = hf_hub_download(repo_id, rel, repo_type="dataset", local_dir=tmp, token=token)
            pf = pq.ParquetFile(local_pq)
            cols = [c for c in {text_col, "audio", speaker_col, id_col, sr_col} if c and c in pf.schema_arrow.names]
            row_idx = 0
            for batch in pf.iter_batches(batch_size=64, columns=cols):
                for r in batch.to_pylist():
                    row_idx += 1
                    text = r.get(text_col)
                    if not text or not isinstance(text, str):
                        continue
                    aud = r.get("audio")
                    try:
                        if isinstance(aud, dict) and aud.get("bytes") is not None:
                            wav, sr = _decode_audio_bytes(aud["bytes"])
                        elif isinstance(aud, (bytes, bytearray)):
                            wav, sr = _decode_audio_bytes(bytes(aud))
                        elif isinstance(aud, (list, np.ndarray)):
                            wav = np.asarray(aud, dtype=np.float32)
                            sr = int(r[sr_col]) if sr_col and r.get(sr_col) else 44100
                        else:
                            continue
                    except Exception:
                        continue
                    spk = str(r.get(speaker_col)) if speaker_col and r.get(speaker_col) is not None else f"{source_name}_spk0"
                    cid = str(r.get(id_col)) if id_col and r.get(id_col) is not None else f"{source_name}_{matched.index(rel):03d}_{row_idx:06d}"
                    yield {
                        "id": f"{source_name}:{cid}",
                        "source": source_name,
                        "speaker": f"{source_name}:{spk}",
                        "text": text,
                        "text_harakat": "",
                        "style": "",
                        "lang": "fa",
                        "wav": wav,
                        "sr": sr,
                    }
        if on_file_done is not None:
            on_file_done(rel)


def sidon_records(tf, source: str, rel: str) -> Iterator[dict]:
    """Read adjacent WebDataset members, keeping at most one recording in memory."""
    def unpack(stem, entry):
        meta = entry.get("meta", {})
        if "audio" not in entry:
            return
        uid = f"{source}:{rel}:{stem}"
        if source == "yodas2_sidon":
            u = meta.get("utterances") or {}
            if isinstance(u, dict):
                segments = zip(u.get("start", []), u.get("end", []), u.get("text", []), strict=True)
            else:
                segments = ((e["start"], e["end"], e["text"]) for e in u)
            speaker = "unknown"
        else:
            text = entry.get("txt") or meta.get("sentence") or meta.get("text") or meta.get("transcript")
            segments = [(0, None, text)]
            speaker = meta.get("client_id") or meta.get("speaker_id") or "unknown"
        with sf.SoundFile(io.BytesIO(entry["audio"])) as audio:
            sr = audio.samplerate
            for i, (start, end, text) in enumerate(segments):
                if not isinstance(text, str) or not re.search(r"[آ-ی]", text):
                    continue
                if source == "yodas2_sidon" and end is None:
                    continue
                lo = round(float(start) * sr)
                hi = len(audio) if end is None else round(float(end) * sr)
                if lo < 0 or hi > len(audio) + sr // 20 or lo >= min(hi, len(audio)):
                    continue
                audio.seek(lo)
                yield dict(id=f"{uid}:{i}", source=source, speaker=f"{source}:{speaker}",
                           text=text.strip(), text_harakat="", style="", lang="fa",
                           wav=audio.read(hi - lo, dtype="float32"), sr=sr,
                           recording_id=str(meta.get("video_id") or stem),
                           start_sec=lo / sr, end_sec=min(hi, len(audio)) / sr)

    current, entry = None, {}
    for member in tf:
        if not member.isfile():
            continue
        match = re.match(r"^(.+?)\.(metadata\.json|json|txt|flac|wav|mp3|ogg)$", member.name)
        if not match:
            continue
        stem, ext = match.groups()
        if stem != current:
            if current is not None:
                yield from unpack(current, entry)
            current, entry = stem, {}
        raw = tf.extractfile(member).read()
        if ext.endswith("json"):
            entry["meta"] = json.loads(raw)
        elif ext == "txt":
            entry["txt"] = raw.decode().strip()
        else:
            entry["audio"] = raw
    if current is not None:
        yield from unpack(current, entry)


def iter_sidon_webdataset(
    repo_id: str,
    file_patterns: List[str],
    source_name: str,
    token: Optional[str] = None,
    max_files: int = 0,
    completed_files: Optional[set] = None,
    on_file_done=None,
) -> Iterator[dict]:
    """Stream WebDataset .tar.gz shards (e.g. commonvoice22_sidon / yodas2_sidon) one shard at a time."""
    import fnmatch
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id, repo_type="dataset")
    matched = sorted({f for pat in file_patterns for f in all_files if fnmatch.fnmatch(f, pat)})
    if max_files > 0:
        matched = matched[:max_files]
    done_set = completed_files or set()
    pending = [f for f in matched if f not in done_set]
    print(f"[{source_name}] Matched {len(matched)} WebDataset shards in {repo_id} ({len(matched) - len(pending)} already done, {len(pending)} remaining)", flush=True)

    for rel in pending:
        with tempfile.TemporaryDirectory(prefix="nimruz_wds_") as tmp:
            local_tar = hf_hub_download(repo_id, rel, repo_type="dataset", local_dir=tmp, token=token)
            count = 0
            with tarfile.open(local_tar, "r|*") as tf:
                for item in sidon_records(tf, source_name, rel):
                    count += 1
                    yield item
            if not count:
                raise ValueError(f"{rel} yielded no audio/text pairs. Check archive schema.")
            print(f"[{source_name}] {rel}: {count} utterances decoded", flush=True)
        if on_file_done is not None:
            on_file_done(rel)


def build_source_iterator(
    source: str,
    local_dir: Optional[Path],
    token: Optional[str],
    max_files: int,
    completed_files: Optional[set] = None,
    on_file_done=None,
) -> Iterator[dict]:
    if source == "local":
        assert local_dir is not None, "--local-dir required for source=local"
        return iter_local_dir(local_dir)
    if source == "mana":
        # Strictly parts 001..069 (parts 070..077 are standard test holdout)
        return iter_hf_parquets(
            "MahtaFetrat/Mana-TTS",
            ["dataset/dataset_part_0[0-6][0-9].parquet"],
            "mana",
            text_col="transcript",
            speaker_col=None,
            id_col="file name",
            sr_col="samplerate",
            token=token,
            max_files=max_files,
            completed_files=completed_files,
            on_file_done=on_file_done,
        )
    if source == "neyshekar":
        return iter_hf_parquets(
            "sananazari/Neyshekar",
            ["data/train-*.parquet"],
            "neyshekar",
            text_col="text",
            speaker_col="speaker_id",
            id_col="id",
            token=token,
            max_files=max_files,
            completed_files=completed_files,
            on_file_done=on_file_done,
        )
    if source == "cv22_sidon":
        return iter_sidon_webdataset(
            "sarulab-speech/commonvoice22_sidon",
            ["fa/train-*.tar.gz"],
            "cv22_sidon",
            token=token,
            max_files=max_files,
            completed_files=completed_files,
            on_file_done=on_file_done,
        )
    if source == "yodas2_sidon":
        return iter_sidon_webdataset(
            "sarulab-speech/yodas2_sidon",
            ["fa/train-*.tar.gz", "fa000/train-*.tar.gz"],
            "yodas2_sidon",
            token=token,
            max_files=max_files,
            completed_files=completed_files,
            on_file_done=on_file_done,
        )
    if source == "nava_yt":
        return iter_hf_parquets(
            "xmanii/Nava-Persian-ASR-v1",
            ["additions/youtube-agreement/train-*.parquet"],
            "nava_yt",
            text_col="text",
            speaker_col="recording_id",
            id_col="id",
            token=token,
            max_files=max_files,
            completed_files=completed_files,
            on_file_done=on_file_done,
        )
    raise ValueError(f"Unknown source: {source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-curate clean Persian TTS data into AudioVAE V2 latent shards")
    parser.add_argument("--audiovae", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True, help="mana neyshekar cv22_sidon yodas2_sidon nava_yt local")
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--max-hours-per-source", type=float, default=60.0)
    parser.add_argument("--max-files", type=int, default=0, help="Cap parquet/tar files per source (0 = all)")
    parser.add_argument("--min-hnr", type=float, default=0.45)
    parser.add_argument("--min-voiced", type=float, default=0.35)
    parser.add_argument("--min-dur", type=float, default=1.5)
    parser.add_argument("--max-dur", type=float, default=18.0)
    parser.add_argument("--save-ref-clips", type=int, default=20, help="Save top cleanest 6-10s WAVs for voice baking")
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional private HF dataset repo ID")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = args.out_dir / "ref_clips"
    ref_dir.mkdir(exist_ok=True)

    vae = AudioVAEV2Encoder.from_checkpoint(args.audiovae, device=args.device)

    # Pre-encode a clean low-level room-tone silence patch (160 ms) for latent pause splicing
    rng = np.random.default_rng(0)
    room_tone = (rng.standard_normal(16000).astype(np.float32) * 1e-4)
    silence_patches = vae.encode_patches(room_tone).cpu().to(torch.float16)
    torch.save(silence_patches[2:3].contiguous(), args.out_dir / "silence_patch.pt")  # middle patch avoids conv startup transient

    remote_files: set = set()
    if args.push_to_hub:
        from huggingface_hub import HfApi

        _api = HfApi(token=token)
        _api.create_repo(args.push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        snapshot = _api.dataset_info(args.push_to_hub)
        if not snapshot.private:
            raise RuntimeError("Refusing to upload latent data to a public repository")
        revision = snapshot.sha
        remote_files = {f.rfilename for f in snapshot.siblings}

    buffer: List[dict] = []
    saved_refs: List[Tuple[float, str]] = []

    def flush_shard(src_tag: str, shard_num: int, src_manifest_path: Path, completed: set) -> int:
        nonlocal buffer, revision
        if not buffer:
            return shard_num
        shard_name = f"shard_{src_tag}_{shard_num:05d}.pt"
        shard_path = args.out_dir / shard_name
        torch.save(buffer, shard_path)
        with src_manifest_path.open("a", encoding="utf-8") as mf:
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
                    "cps": item.get("cps", 0.0),
                    "speed": item.get("speed", "normal"),
                }
                meta.update(item.get("provenance", {}))
                mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
        print(f"Wrote {shard_name} ({len(buffer)} clips, {shard_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        if args.push_to_hub:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            prog_path = args.out_dir / f"progress_{src_tag}.json"
            prog_path.write_text(json.dumps({"completed_files": sorted(completed)}, indent=2), encoding="utf-8")
            from huggingface_hub import CommitOperationAdd
            result = api.create_commit(
                repo_id=args.push_to_hub, repo_type="dataset", parent_commit=revision,
                commit_message=f"Append {shard_name} and resume metadata",
                operations=[CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f))
                            for f in (shard_path, src_manifest_path, prog_path)],
            )
            revision = result.oid
            print(f"Committed {shard_name} at {revision}", flush=True)
        buffer = []
        return shard_num + 1

    for src in args.sources:
        src_manifest_path = args.out_dir / f"manifest_{src}.jsonl"
        seen_ids: set = set()
        kept_sec = 0.0
        completed_files: set = set()
        src_shard_num = 0

        # Auto-resume from Hugging Face Hub if prior shards/manifests exist for this source
        if args.push_to_hub:
            from huggingface_hub import hf_hub_download

            m_rel = f"manifest_{src}.jsonl"
            if m_rel in remote_files:
                dl_m = hf_hub_download(args.push_to_hub, m_rel, repo_type="dataset", token=token)
                src_manifest_path.write_text(Path(dl_m).read_text(encoding="utf-8"), encoding="utf-8")
                for line in src_manifest_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    seen_ids.add(r["id"])
                    kept_sec += float(r.get("dur", 0.0))
            p_rel = f"progress_{src}.json"
            if p_rel in remote_files:
                dl_p = hf_hub_download(args.push_to_hub, p_rel, repo_type="dataset", token=token)
                completed_files.update(json.loads(Path(dl_p).read_text(encoding="utf-8")).get("completed_files", []))
            existing_nums = [
                int(m.group(1))
                for f in remote_files
                if (m := re.fullmatch(rf"shard_{re.escape(src)}_(\d+)\.pt", f))
            ]
            if existing_nums:
                src_shard_num = max(existing_nums) + 1
            if seen_ids:
                print(
                    f"[{src}] Auto-resuming from HF Hub: {len(seen_ids)} clips ({kept_sec / 3600:.2f}h) already uploaded, "
                    f"next shard={src_shard_num:05d}, completed_files={len(completed_files)}",
                    flush=True,
                )
        else:
            src_shard_num = len(sorted(args.out_dir.glob(f"shard_{src}_*.pt")))

        checked = 0
        kept = 0
        max_sec = args.max_hours_per_source * 3600.0
        min_hnr = min(args.min_hnr, 0.38) if src in ("yodas2_sidon", "nava_yt") else args.min_hnr

        if kept_sec >= max_sec:
            print(f"[{src}] Already reached {kept_sec / 3600:.2f}h >= {args.max_hours_per_source:.2f}h cap; skipping.", flush=True)
            continue

        try:
            it = build_source_iterator(
                src,
                args.local_dir,
                token,
                args.max_files,
                completed_files=completed_files,
                on_file_done=completed_files.add,
            )
            for raw_item in it:
                if kept_sec >= max_sec:
                    break
                if raw_item["id"] in seen_ids:
                    continue
                checked += 1
                wav_16k = resample_16k(raw_item["wav"], int(raw_item["sr"]))
                wav_16k = trim_silence(wav_16k, 16000)
                dur = len(wav_16k) / 16000.0
                if not (args.min_dur <= dur <= args.max_dur):
                    continue

                lang = raw_item.get("lang", "fa")
                text_clean = normalize_for_tts(raw_item["text"], expand_numbers=(lang == "fa"), keep_harakat=True)
                if len(text_clean) < 4:
                    continue
                cps = len(text_clean.replace(" ", "")) / max(dur, 0.5)
                if lang == "fa" and not (2.0 <= cps <= 28.0):
                    continue

                metrics = acoustic_metrics(wav_16k, 16000)
                if metrics["voiced_share"] < args.min_voiced or metrics["hnr"] < min_hnr:
                    continue

                peak = float(np.max(np.abs(wav_16k)))
                if peak < 0.01:
                    continue
                if peak > 0.99:
                    wav_16k = wav_16k * (0.95 / peak)

                patches = vae.encode_patches(wav_16k).cpu().to(torch.float16).contiguous()
                style = raw_item.get("style") or (infer_persian_style(text_clean, metrics, dur) if lang == "fa" else "normal")

                buffer.append(
                    {
                        "id": raw_item["id"],
                        "source": raw_item.get("source", src),
                        "speaker": raw_item["speaker"],
                        "lang": lang,
                        "style": style,
                        "text": text_clean,
                        "text_harakat": raw_item.get("text_harakat", ""),
                        "dur": round(dur, 3),
                        "hnr": round(metrics["hnr"], 4),
                        "cps": round(cps, 2),
                        "speed": classify_speed(cps),
                        "provenance": {k: raw_item[k] for k in ("recording_id", "start_sec", "end_sec") if k in raw_item},
                        "latents": patches,
                    }
                )
                seen_ids.add(raw_item["id"])
                kept += 1
                kept_sec += dur

                # Keep cleanest 6-10s clips for voice KV-cache baking
                if lang == "fa" and 5.5 <= dur <= 10.0 and len(saved_refs) < args.save_ref_clips and metrics["hnr"] >= 0.60:
                    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_item["id"])[:64]
                    ref_wav_path = ref_dir / f"{safe_name}.wav"
                    sf.write(ref_wav_path, wav_16k, 16000)
                    saved_refs.append((metrics["hnr"], str(ref_wav_path)))

                if len(buffer) >= args.shard_size:
                    src_shard_num = flush_shard(src, src_shard_num, src_manifest_path, completed_files)
        except Exception as exc:
            # Only tolerate missing access to optional input corpora. Upload failures must stop.
            from huggingface_hub.errors import GatedRepoError
            if not isinstance(exc, GatedRepoError) or src not in ("cv22_sidon", "yodas2_sidon"):
                raise
            print(f"[{src}] Gated dataset unavailable. Check access for HF_TOKEN.", flush=True)

        src_shard_num = flush_shard(src, src_shard_num, src_manifest_path, completed_files)
        print(f"[{src}] Done: added {kept}/{checked} new clips (total {kept_sec / 3600:.2f}h)", flush=True)

    # Also write combined local manifest.jsonl for local-only workflows
    combined_manifest = args.out_dir / "manifest.jsonl"
    with combined_manifest.open("w", encoding="utf-8") as out_mf:
        for mf_path in sorted(args.out_dir.glob("manifest_*.jsonl")):
            out_mf.write(mf_path.read_text(encoding="utf-8"))

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, repo_type="dataset", private=True, exist_ok=True)
        if "silence_patch.pt" not in remote_files:
            api.upload_file(path_or_fileobj=str(args.out_dir / "silence_patch.pt"),
                            path_in_repo="silence_patch.pt", repo_id=args.push_to_hub, repo_type="dataset")
        for _, ref_path in saved_refs:
            p = Path(ref_path)
            if p.exists():
                api.upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo=f"ref_clips/{p.name}",
                    repo_id=args.push_to_hub,
                    repo_type="dataset",
                )
        print(f"Private dataset revision: {api.dataset_info(args.push_to_hub).sha}")


if __name__ == "__main__":
    main()
