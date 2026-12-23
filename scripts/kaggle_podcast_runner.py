"""Full-speed multi-GPU (Kaggle 2× T4 / multi-GPU) podcast ingestion orchestrator.

Accepts a JSON queue exported from Studio Scout (or simple URL entries: direct audio URLs,
Archive.org item pages, or RSS feed URLs), downloads raw audio concurrently on the cloud
network, balances recordings across ALL visible CUDA GPUs by duration, runs parallel
`data.podcast_ingest run` workers, pulls & merges the shared `speaker_registry.npz` from
private Hugging Face before `pack`, uploads clean review FLACs + CSVs + listening pack +
updated registry to private HF, and creates a compact `<batch>_sync_pack.zip`.

Usage:
    python scripts/kaggle_podcast_runner.py \
        --queue /kaggle/working/kaggle_queue.json \
        --batch-name kaggle_batch01 \
        --hf-repo xmanii/pashmak-podcast-studio \
        --work-dir /kaggle/working/pashmak_ingest
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.podcast_ingest import (
    AUDIO_EXTS,
    SOURCE_COLUMNS,
    ffprobe,
    pull_registry_from_hf,
    sha256_file,
    slug,
)

UA = "NimruzPashmakKaggleIngest/1.0 (+https://github.com/xmannii/nimruz-tts)"


def _urlopen(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except Exception as exc:
        if "certificate verify failed" not in str(exc).lower():
            raise
        return urllib.request.urlopen(req, timeout=timeout, context=ssl._create_unverified_context())


def _expand_entry(entry: dict[str, Any] | str) -> list[dict[str, Any]]:
    """Expand one queue item into direct audio download specs.

    Supports:
      - Direct audio URL string or dict `{url, show, episode, speakers, gender, license_tier, license_note}`
      - Archive.org collection URL `https://archive.org/details/<id>` (with optional `max_files`, default 4)
      - RSS feed URL (with optional `max_episodes`, default 4)
    """
    if isinstance(entry, str):
        item: dict[str, Any] = {"url": entry.strip()}
    else:
        item = dict(entry)
    url = str(item.get("url") or "").strip()
    if not url:
        return []
    low = url.lower().split("?")[0]

    # 1) Archive.org item page -> expand original audio files
    m_arch = re.match(r"https?://(?:www\.)?archive\.org/details/([^/?#]+)", url, re.I)
    if m_arch:
        ident = m_arch.group(1)
        max_files = int(item.get("max_files") or 4)
        meta = json.loads(_urlopen(f"https://archive.org/metadata/{urllib.parse.quote(ident)}", timeout=25).read().decode("utf-8", "replace"))
        md = meta.get("metadata") or {}
        show = str(item.get("show") or md.get("title") or ident)
        lic_url = str(md.get("licenseurl") or "")
        lic_tier = str(item.get("license_tier") or ("tier_a_owned_clean" if ("creativecommons.org/licenses/by/" in lic_url.lower() or "publicdomain" in lic_url.lower()) else "pending_review"))
        lic_note = str(item.get("license_note") or lic_url or url)
        out = []
        for f in meta.get("files") or []:
            name = str(f.get("name") or "")
            if f.get("source") == "original" and Path(name.lower()).suffix in AUDIO_EXTS:
                aurl = f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"
                out.append({
                    **item,
                    "url": aurl,
                    "show": show,
                    "episode": Path(name).stem,
                    "license_tier": lic_tier,
                    "license_note": lic_note,
                })
                if len(out) >= max_files:
                    break
        return out

    # 2) Direct audio file
    if Path(low).suffix in AUDIO_EXTS:
        return [item]

    # 3) RSS feed URL -> expand top N enclosures
    max_eps = int(item.get("max_episodes") or 4)
    raw = _urlopen(url, timeout=25).read(2_500_000).decode("utf-8", "replace")
    parts = re.split(r"<item[\s>]", raw, flags=re.I)
    if len(parts) <= 1:
        # Might still be a direct audio URL without extension (e.g. podcast redirect)
        return [item]
    m_title = re.search(r"<title[^>]*>(.*?)</title>", parts[0], re.I | re.S)
    show = str(item.get("show") or (re.sub(r"<!\[CDATA\[(.*?)\]\]>|<[^>]+>", r"\1", m_title.group(1), flags=re.S).strip() if m_title else slug(url)))
    out = []
    for chunk in parts[1:]:
        enc = re.search(r'<enclosure[^>]+url=["\']([^"\']+)["\']', chunk, re.I)
        if not enc:
            continue
        ep_url = enc.group(1).replace("&amp;", "&").strip()
        et = re.search(r"<title[^>]*>(.*?)</title>", chunk, re.I | re.S)
        ep_name = re.sub(r"<!\[CDATA\[(.*?)\]\]>|<[^>]+>", r"\1", et.group(1), flags=re.S).strip() if et else f"ep_{len(out)+1:02d}"
        out.append({
            **item,
            "url": ep_url,
            "show": show,
            "episode": ep_name[:120],
            "license_tier": str(item.get("license_tier") or "pending_review"),
            "license_note": str(item.get("license_note") or url),
        })
        if len(out) >= max_eps:
            break
    return out


def _download_one(spec: dict[str, Any], raw_dir: Path) -> dict[str, str] | None:
    url = str(spec["url"]).strip()
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if ext not in AUDIO_EXTS:
        ext = ".mp3"
    show = str(spec.get("show") or slug(Path(urllib.parse.urlparse(url).path).stem))
    episode = str(spec.get("episode") or Path(urllib.parse.urlparse(url).path).stem)
    h = hashlib.sha1(url.encode()).hexdigest()[:8]
    fname = f"{slug(show)}_{slug(episode)[:32]}_{h}{ext}"
    dst = raw_dir / fname
    if not dst.is_file() or dst.stat().st_size < 16_384:
        tmp = dst.with_suffix(ext + ".partial")
        for attempt in range(3):
            try:
                with _urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
                    while True:
                        buf = resp.read(512 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                tmp.replace(dst)
                break
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                if attempt == 2:
                    print(f"[download] FAILED {url}: {exc}", flush=True)
                    return None
                time.sleep(2 * (attempt + 1))

    try:
        info = ffprobe(dst)
    except Exception as exc:
        print(f"[ffprobe] FAILED {dst.name}: {exc}", flush=True)
        return None

    row = {c: "" for c in SOURCE_COLUMNS}
    row.update({
        "file": dst.name,
        "recording_id": f"pod:{slug(dst.stem)}",
        "show": show,
        "episode": episode,
        "speakers": str(spec.get("speakers") or ""),
        "gender": str(spec.get("gender") or ""),
        "style": str(spec.get("style") or "conversational"),
        "license_tier": str(spec.get("license_tier") or "pending_review"),
        "license_note": str(spec.get("license_note") or url),
        "skip_head_sec": str(spec.get("skip_head_sec") or "0"),
        "skip_tail_sec": str(spec.get("skip_tail_sec") or "0"),
        "include": "1",
        "sha256": sha256_file(dst),
        "duration_sec": str(info["duration_sec"]),
        "sample_rate": str(info["sample_rate"]),
        "bit_rate_kbps": str(info["bit_rate_kbps"]),
        "channels": str(info["channels"]),
    })
    print(f"[download] OK {dst.name} ({info['duration_sec']/60:.1f} min, {info['sample_rate']} Hz, {info['bit_rate_kbps']} kbps)", flush=True)
    return row


def balance_shards(rows: list[dict[str, str]], num_gpus: int) -> list[list[str]]:
    """Greedy longest-duration-first assignment across GPUs so all GPUs finish together."""
    k = max(1, int(num_gpus))
    bins: list[list[str]] = [[] for _ in range(k)]
    loads = [0.0] * k
    ordered = sorted(rows, key=lambda r: float(r.get("duration_sec") or 0.0), reverse=True)
    for r in ordered:
        idx = min(range(k), key=lambda i: loads[i])
        bins[idx].append(r["file"])
        loads[idx] += float(r.get("duration_sec") or 0.0)
    return [b for b in bins if b]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue", required=True, help="Path to JSON list of Scout/URL entries")
    ap.add_argument("--batch-name", required=True, help="Unique batch name (e.g. kaggle_batch01)")
    ap.add_argument("--hf-repo", default="xmanii/pashmak-podcast-studio")
    ap.add_argument("--work-dir", default="/kaggle/working/pashmak_ingest")
    ap.add_argument("--zip-out", default="", help="Optional path for compact CSV+listening sync zip")
    ap.add_argument("--asr-batch", type=int, default=16)
    ap.add_argument("--ast-batch", type=int, default=64)
    ap.add_argument("--sv-batch", type=int, default=32)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--dl-workers", type=int, default=4)
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    work = Path(args.work_dir).resolve()
    raw_dir = work / "raw" / args.batch_name
    out_root = work / "outputs" / "podcast_ingest"
    batch_out = out_root / args.batch_name
    raw_dir.mkdir(parents=True, exist_ok=True)
    batch_out.mkdir(parents=True, exist_ok=True)

    # 1. Expand URL queue
    raw_entries = json.loads(Path(args.queue).read_text(encoding="utf-8"))
    if isinstance(raw_entries, dict) and "items" in raw_entries:
        raw_entries = raw_entries["items"]
    expanded: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for ent in raw_entries:
        for spec in _expand_entry(ent):
            u = str(spec.get("url") or "").strip()
            if u and u not in seen_urls:
                seen_urls.add(u)
                expanded.append(spec)
    print(f"[queue] expanded {len(raw_entries)} input entries -> {len(expanded)} audio files", flush=True)
    if not expanded:
        raise SystemExit("Queue resolved to 0 audio files.")

    # 2. Parallel download on cloud gigabit link
    rows: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.dl_workers) as pool:
        futs = [pool.submit(_download_one, sp, raw_dir) for sp in expanded]
        for fut in as_completed(futs):
            r = fut.result()
            if r:
                rows.append(r)
    if not rows:
        raise SystemExit("All downloads failed.")
    rows.sort(key=lambda r: r["file"])
    with (raw_dir / "sources.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tot_h = sum(float(r["duration_sec"]) for r in rows) / 3600.0
    print(f"[download] ready: {len(rows)} files ({tot_h:.2f} raw hours) in {time.time()-t0:.0f}s", flush=True)

    # 3. Detect CUDA GPUs and launch parallel workers (full 2× T4 speed!)
    import torch
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    shards = balance_shards(rows, max(1, ngpu))
    print(f"[run] detected {ngpu} CUDA GPU(s) -> launching {len(shards)} parallel worker(s)", flush=True)

    procs: list[tuple[int, subprocess.Popen]] = []
    for gpu_idx, file_list in enumerate(shards):
        env = dict(os.environ)
        if ngpu > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        cmd = [
            sys.executable, "-u", "-m", "data.podcast_ingest", "run",
            "--input", str(raw_dir),
            "--out", str(batch_out),
            "--files", *file_list,
            "--device", "cuda" if ngpu > 0 else "cpu",
            "--asr-batch", str(args.asr_batch),
            "--ast-batch", str(args.ast_batch),
            "--sv-batch", str(args.sv_batch),
        ]
        if args.max_clips:
            cmd += ["--max-clips", str(args.max_clips)]
        shard_h = sum(float(r["duration_sec"]) for r in rows if r["file"] in file_list) / 3600.0
        print(f"  [gpu {gpu_idx}] {len(file_list)} files ({shard_h:.2f} h): {file_list}", flush=True)
        procs.append((gpu_idx, subprocess.Popen(cmd, env=env, cwd=str(ROOT))))

    failed = []
    for gpu_idx, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_idx, rc))
    if failed:
        raise SystemExit(f"Worker GPU failure: {failed}")
    print(f"[run] all {len(shards)} GPU worker(s) finished in {(time.time()-t0)/60:.1f} min", flush=True)

    # 4. Pull & merge shared speaker_registry.npz from private HF before packing
    if args.hf_repo and not args.no_upload:
        try:
            pulled = pull_registry_from_hf(args.hf_repo, out_root)
            print(f"[sync] pulled shared speaker_registry.npz from {args.hf_repo}: {pulled}", flush=True)
        except Exception as exc:
            print(f"[sync] note: no existing registry pulled ({exc})", flush=True)

    # 5. Pack (links speakers across episodes & synced PC/Kaggle registry, builds CSVs + listening/ + dashboard)
    subprocess.run(
        [sys.executable, "-u", "-m", "data.podcast_ingest", "pack",
         "--out", str(batch_out), "--input", str(raw_dir), "--catalog-dir", str(out_root)],
        cwd=str(ROOT), check=True,
    )

    # 6. Upload to private HF dataset (FLACs + CSVs + listening/ + updated speaker_registry.npz)
    if args.hf_repo and not args.no_upload:
        subprocess.run(
            [sys.executable, "-u", "-m", "data.podcast_ingest", "upload",
             "--out", str(batch_out), "--repo", args.hf_repo,
             "--batch-name", args.batch_name, "--catalog-dir", str(out_root)],
            cwd=str(ROOT), check=True,
        )

    # 7. Write compact sync zip (CSVs + JSONs + dashboard.html + 40 blind listening FLACs + registry)
    zip_path = Path(args.zip_out) if args.zip_out else (work.parent / f"{args.batch_name}_sync_pack.zip")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("summary.json", "speakers.json", "config.json", "clips.csv", "speakers.csv", "recordings.csv"):
            p = batch_out / fn
            if p.is_file():
                zf.write(p, f"{args.batch_name}/{fn}")
        if (raw_dir / "sources.csv").is_file():
            zf.write(raw_dir / "sources.csv", f"{args.batch_name}/sources.csv")
        ldir = batch_out / "listening"
        if ldir.is_dir():
            for lf in sorted(ldir.iterdir()):
                if lf.is_file():
                    zf.write(lf, f"{args.batch_name}/listening/{lf.name}")
        for top in ("catalog.json", "dashboard.html", "speaker_registry.npz"):
            tp = out_root / top
            if tp.is_file():
                zf.write(tp, top)
    print(f"[zip] wrote compact sync pack: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB)", flush=True)

    # 8. Clean up heavy raw MP3s so Kaggle /kaggle/working stays lean
    if not args.keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"[done] {args.batch_name} complete in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
