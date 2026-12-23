"""Pashmak Studio Scout — Local Interactive Web UI for Discovering, Auditing & Downloading Persian Audio.

Features:
  - One-click scanning of Archive.org (strict CC-BY / CC0 / Public Domain) & Persian RSS feeds
  - Paste any RSS feed URL or direct MP3/M4A/FLAC URL to inspect live episodes
  - Built-in 20-second middle-sample Studio QA probe (bandwidth >=12 kHz, pitch-unbiased
    periodicity >=0.78, HNR >=0.55, SNR, hard clipping, M/F gender & F0) + inline <audio> player
  - One-click Download to `podcast-data/scout/` + automatic registration in `podcast-data/sources.csv`
  - One-click Persian creator license outreach template for RSS feeds with `<itunes:email>`

Usage:
    .venv/bin/python scripts/studio_scout_app.py
    # Then open http://127.0.0.1:8787
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
import numpy as np
from scipy import signal
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.podcast_ingest import (
    AN_SR,
    OUT_SR,
    SOURCE_COLUMNS,
    bandwidth_khz,
    ffprobe,
    hard_clip_share,
    infer_gender_from_f0,
    load_sources,
    sha256_file,
    slug,
)
from data.studio_harvester import studio_acoustics
from scripts.scan_cc_persian_audio import (
    UA,
    _load_rss_list,
    _write_csv,
    classify_license_text,
    scan_archive_org,
    scan_rss_feeds,
)

SCAN_DIR = ROOT / "outputs" / "cc_scan"
PREVIEW_DIR = SCAN_DIR / "previews"
STATE_PATH = SCAN_DIR / "scout_state.json"
PODCAST_DIR = ROOT / "podcast-data"
SCOUT_DIR = PODCAST_DIR / "scout"
RSS_CSV_DEFAULT = ROOT / "docs" / "data-discovery" / "2026-12-21" / "podcast_feeds.csv"
YT_CSV_DEFAULT = ROOT / "docs" / "data-discovery" / "2026-12-21" / "youtube_leads.csv"

app = FastAPI(title="Pashmak Studio Scout")


def _validate_http_url(url: str) -> str:
    u = (url or "").strip()
    p = urllib.parse.urlparse(u)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise HTTPException(status_code=400, detail="Only valid http:// or https:// URLs are allowed")
    return u


def _parse_duration_sec(val: Any) -> float:
    s = str(val or "").strip()
    if not s:
        return 0.0
    if ":" in s:
        parts = s.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return 0.0
        if len(nums) == 3:
            return nums[0] * 3600 + nums[1] * 60 + nums[2]
        if len(nums) == 2:
            return nums[0] * 60 + nums[1]
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _minutes(sec: float) -> float:
    return round(float(sec or 0.0) / 60.0, 1)


def _url_hash(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:8]


def _urlopen(req: urllib.request.Request, timeout: float):
    """Open a URL, retrying once if a local VPN/proxy presents an expired certificate."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except Exception as exc:
        msg = str(exc)
        if "CERTIFICATE_VERIFY_FAILED" not in msg and "certificate verify failed" not in msg.lower():
            raise
        ctx = ssl._create_unverified_context()
        return urllib.request.urlopen(req, timeout=timeout, context=ctx)


def _fetch_bytes(url: str, timeout: float = 15.0, max_bytes: int = 2_500_000) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with _urlopen(req, timeout=timeout) as resp:
        return resp.read(max_bytes)


AUDIO_SAVE_EXTS = {".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".wav"}


def _folder_inventory() -> dict[str, Any]:
    rows = load_sources(PODCAST_DIR) if PODCAST_DIR.is_dir() else []
    files = []
    total_sec = 0.0
    for r in rows:
        sec = _parse_duration_sec(r.get("duration_sec"))
        total_sec += sec
        files.append({
            "file": r.get("file") or "",
            "show": r.get("show") or "",
            "episode": r.get("episode") or "",
            "duration_sec": sec,
            "minutes": _minutes(sec),
            "sample_rate": r.get("sample_rate") or "",
            "bit_rate_kbps": r.get("bit_rate_kbps") or "",
            "channels": r.get("channels") or "",
            "license_tier": r.get("license_tier") or "",
            "include": r.get("include") or "",
            "scout": str(r.get("file") or "").replace("\\", "/").startswith("scout/"),
        })
    files.sort(key=lambda x: x["minutes"], reverse=True)
    scout_files = [f for f in files if f["scout"]]
    scout_sec = sum(float(f["duration_sec"] or 0.0) for f in scout_files)
    return {
        "podcast_dir": str(PODCAST_DIR),
        "scout_dir": str(SCOUT_DIR),
        "file_count": len(files),
        "scout_count": len(scout_files),
        "total_minutes": _minutes(total_sec),
        "scout_minutes": _minutes(scout_sec),
        "total_hours": round(total_sec / 3600.0, 2),
        "files": files,
    }


def _existing_download(url: str, downloads: dict[str, Any]) -> dict[str, Any] | None:
    rec = downloads.get(url)
    if rec:
        p = Path(str(rec.get("path") or ""))
        if p.is_file():
            return rec
        cand = PODCAST_DIR / str(rec.get("file") or "")
        if cand.is_file():
            rec = {**rec, "path": str(cand), "file": cand.name}
            return rec
    if not url or not PODCAST_DIR.is_dir():
        return None
    h = _url_hash(url)
    for p in PODCAST_DIR.rglob(f"*_{h}.*"):
        if p.suffix.lower() in AUDIO_SAVE_EXTS and p.is_file():
            rel = p.relative_to(PODCAST_DIR).as_posix()
            return {"file": rel, "path": str(p), "size_mb": round(p.stat().st_size / (1024 * 1024), 2)}
    return None


def _load_state() -> dict[str, Any]:
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"probes": {}, "downloads": {}, "custom_items": []}


def _save_state(st: dict[str, Any]) -> None:
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.partial")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_all_items() -> dict[str, Any]:
    state = _load_state()
    probes = state.get("probes", {})
    downloads = state.get("downloads", {})

    arch = _read_csv(SCAN_DIR / "archive_org_cc_persian.csv")
    rss = _read_csv(SCAN_DIR / "rss_license_and_contacts.csv")
    yt = _read_csv(YT_CSV_DEFAULT)

    items: list[dict[str, Any]] = []
    for r in arch:
        key = f"archive:{r.get('identifier')}"
        audio_url = r.get("sample_audio_url") or ""
        items.append({
            "key": key,
            "source": "archive",
            "title": r.get("title") or r.get("identifier") or "",
            "creator": r.get("creator") or "",
            "hours": float(r["est_hours"]) if r.get("est_hours") else 0.0,
            "minutes": _minutes(float(r["est_hours"]) * 3600.0) if r.get("est_hours") else 0.0,
            "episodes": int(r["audio_files"]) if r.get("audio_files") else 0,
            "license_status": "ALLOW_CC_COMMERCIAL",
            "license_note": r.get("licenseurl") or "",
            "email": "",
            "page_url": r.get("page_url") or "",
            "audio_url": audio_url,
            "rss_url": "",
            "formats": r.get("formats") or "",
            "probe": probes.get(audio_url) or probes.get(key),
            "downloaded": _existing_download(audio_url, downloads) or downloads.get(key),
        })
        if items[-1]["probe"] and items[-1]["probe"].get("duration_sec"):
            items[-1]["sample_minutes"] = _minutes(items[-1]["probe"]["duration_sec"])

    for r in rss:
        url = r.get("url") or ""
        key = f"rss:{hashlib.sha1(url.encode()).hexdigest()[:12]}"
        items.append({
            "key": key,
            "source": "rss",
            "title": r.get("feed") or url,
            "creator": r.get("author") or "",
            "hours": float(r["hours"]) if r.get("hours") else 0.0,
            "minutes": _minutes(float(r["hours"]) * 3600.0) if r.get("hours") else 0.0,
            "episodes": int(r["episodes"]) if r.get("episodes") else 0,
            "license_status": r.get("license_status") or "UNKNOWN",
            "license_note": r.get("license_tag") or r.get("copyright") or r.get("cc_snippet") or "",
            "email": r.get("email") or "",
            "page_url": r.get("website") or url,
            "audio_url": "",
            "rss_url": url,
            "formats": "rss",
            "probe": probes.get(key),
            "downloaded": downloads.get(key),
        })

    for r in yt:
        url = r.get("url") or ""
        key = f"yt:{hashlib.sha1(url.encode()).hexdigest()[:12]}"
        sec = float(r["seconds"]) if r.get("seconds") else 0.0
        items.append({
            "key": key,
            "source": "youtube",
            "title": r.get("title") or url,
            "creator": r.get("channel") or "",
            "hours": round(sec / 3600.0, 2),
            "minutes": _minutes(sec),
            "episodes": 1,
            "license_status": "ALLOW_CC_COMMERCIAL",
            "license_note": r.get("license") or "YouTube CC-BY",
            "email": "",
            "page_url": url,
            "audio_url": "",
            "rss_url": "",
            "formats": "youtube-cc",
            "probe": probes.get(key),
            "downloaded": downloads.get(key),
        })

    for c in state.get("custom_items", []):
        u = c.get("audio_url") or c.get("rss_url") or ""
        probe = probes.get(u) or probes.get(c["key"])
        item = {
            **c,
            "probe": probe,
            "downloaded": _existing_download(c.get("audio_url") or "", downloads) or downloads.get(c["key"]),
        }
        if not item.get("minutes"):
            sec = float((probe or {}).get("duration_sec") or 0.0) or (float(c.get("hours") or 0.0) * 3600.0)
            item["minutes"] = _minutes(sec)
        items.insert(0, item)

    folder = _folder_inventory()
    return {
        "items": items,
        "podcast_dir": str(PODCAST_DIR),
        "scout_dir": str(SCOUT_DIR),
        "downloaded_count": folder["file_count"],
        "scout_count": folder.get("scout_count") or 0,
        "folder_minutes": folder["total_minutes"],
        "scout_minutes": folder.get("scout_minutes") or 0,
        "folder_hours": folder["total_hours"],
        "probed_count": len(probes),
        "folder": folder,
    }


def _parse_rss_episodes(rss_url: str, limit: int = 25) -> dict[str, Any]:
    raw = _fetch_bytes(rss_url, timeout=18.0, max_bytes=2_500_000)
    text = raw.decode("utf-8", errors="replace")
    parts = re.split(r"<item[\s>]", text, flags=re.I)
    head = parts[0]

    def _tag(blob: str, pat: str) -> str:
        m = re.search(pat, blob, re.I | re.S)
        if not m:
            return ""
        val = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", m.group(1), flags=re.S)
        val = re.sub(r"<[^>]+>", " ", val)
        return re.sub(r"\s+", " ", val).strip()

    show_title = _tag(head, r"<title[^>]*>(.*?)</title>")[:160]
    lic_tag = _tag(head, r"<(?:podcast|cc|creativeCommons):license[^>]*>(.*?)</(?:podcast|cc|creativeCommons):license>")[:240]
    cpr = _tag(head, r"<copyright[^>]*>(.*?)</copyright>")[:240]
    email = _tag(head, r"<itunes:email[^>]*>(.*?)</itunes:email>") or _tag(head, r"<managingEditor[^>]*>(.*?)</managingEditor>")
    lic_status = classify_license_text(lic_tag or cpr)

    episodes = []
    for chunk in parts[1 : limit + 1]:
        enc = re.search(r'<enclosure[^>]+url=["\']([^"\']+)["\']', chunk, re.I)
        if not enc:
            continue
        ep_url = enc.group(1).replace("&amp;", "&").strip()
        ep_title = _tag(chunk, r"<title[^>]*>(.*?)</title>")[:160] or "Episode"
        dur = _tag(chunk, r"<itunes:duration[^>]*>(.*?)</itunes:duration>")[:32]
        pub = _tag(chunk, r"<pubDate[^>]*>(.*?)</pubDate>")[:32]
        sec = _parse_duration_sec(dur)
        episodes.append({
            "title": ep_title,
            "audio_url": ep_url,
            "duration": dur,
            "duration_sec": sec,
            "minutes": _minutes(sec),
            "pub_date": pub,
        })
    return {
        "show": show_title or rss_url,
        "rss_url": rss_url,
        "license_status": lic_status,
        "license_note": lic_tag or cpr,
        "email": email,
        "episodes": episodes,
    }


def _probe_audio_url(url: str, sample_sec: int = 20) -> dict[str, Any]:
    """Fast 20-second middle-sample Pashmak Studio QA probe (downloads ~300 KB, not full file)."""
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    wav_path = PREVIEW_DIR / f"{h}.wav"

    # 1) Metadata probe via ffprobe
    sr, kbps, ch, dur, codec = 0, 0, 0, 0.0, ""
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,bit_rate:stream=sample_rate,channels,codec_name",
             "-of", "json", url],
            capture_output=True, text=True, timeout=20, check=True,
        )
        j = json.loads(pr.stdout)
        st = next((s for s in j.get("streams", []) if s.get("sample_rate")), {})
        fmt = j.get("format", {})
        dur = round(float(fmt.get("duration") or 0.0), 1)
        kbps = round(int(fmt.get("bit_rate") or 0) / 1000)
        sr = int(st.get("sample_rate") or 0)
        ch = int(st.get("channels") or 0)
        codec = str(st.get("codec_name") or "")
    except Exception:
        pass

    # Seek past intro music (25% into episode or 45s, safely before end)
    seek_s = 0.0
    if dur > 90:
        seek_s = min(max(45.0, dur * 0.20), max(0.0, dur - sample_sec - 5.0))
    elif dur > sample_sec + 15:
        seek_s = 10.0

    # 2) Stream 20 seconds at 48 kHz mono float32
    cmd = ["ffmpeg", "-v", "error"]
    if seek_s > 0:
        cmd += ["-ss", f"{seek_s:.1f}"]
    cmd += [
        "-t", str(sample_sec), "-i", url, "-vn", "-ac", "1",
        "-af", f"aresample={OUT_SR}:resampler=soxr:precision=28",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=45)
    if res.returncode != 0 or len(res.stdout) < OUT_SR * 4:
        # Retry from t=0 if server ignored range seek
        cmd0 = [
            "ffmpeg", "-v", "error", "-t", str(sample_sec), "-i", url, "-vn", "-ac", "1",
            "-af", f"aresample={OUT_SR}:resampler=soxr:precision=28",
            "-f", "f32le", "pipe:1",
        ]
        res = subprocess.run(cmd0, capture_output=True, timeout=45)
        seek_s = 0.0
        if res.returncode != 0 or len(res.stdout) < OUT_SR * 2:
            raise HTTPException(status_code=502, detail=f"ffmpeg could not read stream: {res.stderr.decode('utf-8', 'ignore')[:220]}")

    y48 = np.frombuffer(res.stdout, dtype=np.float32).copy()
    clip_sh = hard_clip_share(y48)
    bw = bandwidth_khz(y48)
    peak = float(np.abs(y48).max()) if len(y48) else 0.0
    gain = min(1.0, 0.891 / peak) if peak > 0 else 1.0
    sf.write(wav_path, (y48 * gain).astype(np.float32), OUT_SR, subtype="PCM_16")

    y16 = signal.resample_poly(y48, 1, 3).astype(np.float32)
    ac = studio_acoustics(y16, sr=AN_SR, raw_clip_share=clip_sh) if len(y16) >= AN_SR else {}
    per = float(ac.get("periodicity", 0.0))
    hnr = float(ac.get("hnr", 0.0))
    snr = float(ac.get("snr_proxy_db", 0.0))
    f0 = ac.get("f0_hz")
    gender = infer_gender_from_f0([f0]) if f0 else "U"

    fails = []
    warns = []
    if bw < 12.0:
        fails.append(f"Low bandwidth ({bw:.1f} kHz < 12 kHz)")
    if sr and sr < 24000:
        fails.append(f"Low sample rate ({sr} Hz)")
    elif sr and sr < 44100:
        warns.append(f"SR {sr} Hz (<44.1 kHz)")
    if kbps and kbps < 96:
        fails.append(f"Low bitrate ({kbps} kbps)")
    elif kbps and kbps < 128:
        warns.append(f"Bitrate {kbps} kbps (<128k)")
    if clip_sh > 1e-4:
        fails.append(f"Hard clipping ({clip_sh:.4f})")
    if per < 0.72:
        fails.append(f"Low clarity / reverb (periodicity {per:.2f} < 0.72)")
    elif per < 0.78:
        warns.append(f"Borderline periodicity ({per:.2f})")
    if hnr < 0.50:
        fails.append(f"Low HNR ({hnr:.2f} < 0.50)")
    elif hnr < 0.58:
        warns.append(f"Borderline HNR ({hnr:.2f})")
    if snr < 18.0:
        fails.append(f"Noisy / music bed? (SNR {snr:.1f} dB < 18 dB)")
    elif snr < 22.0:
        warns.append(f"Modest SNR ({snr:.1f} dB)")

    verdict = "REJECT" if fails else ("BORDERLINE" if warns else "PASS")
    return {
        "verdict": verdict,
        "fails": fails,
        "warns": warns,
        "sample_rate": sr,
        "bit_rate_kbps": kbps,
        "channels": ch,
        "duration_sec": dur,
        "minutes": _minutes(dur),
        "codec": codec,
        "seek_sec": round(seek_s, 1),
        "bandwidth_khz": bw,
        "periodicity": round(per, 3),
        "hnr": round(hnr, 3),
        "snr_proxy_db": round(snr, 1),
        "clip_share": round(clip_sh, 6),
        "f0_hz": round(float(f0), 1) if f0 else None,
        "gender": gender,
        "preview_url": f"/api/preview/{h}.wav?t={int(time.time())}",
    }


SUGGEST_NOTE = (
    "Suggested 4–6 studio PASS sessions (~3–6 h) from this show; "
    "aim for 10–15+ distinct hosts overall, balanced M/F; "
    "trainer caps per-speaker share automatically"
)
SUGGEST_MIN_MINUTES = 180.0
SUGGEST_SWEET_MINUTES = 240.0
SUGGEST_TARGET_MINUTES = 300.0
SUGGEST_MAX_MINUTES = 360.0
SUGGEST_MAX_EPISODES = 6
PROBE_BATCH = 16


def _spread_order(n: int) -> list[int]:
    """Visit first, last, then midpoints so picks span the episode list."""
    if n <= 0:
        return []
    order: list[int] = []
    seen: set[int] = set()

    def add(i: int) -> None:
        if 0 <= i < n and i not in seen:
            seen.add(i)
            order.append(i)

    add(0)
    add(n - 1)
    queue = [(0, n - 1)]
    while queue:
        a, b = queue.pop(0)
        mid = (a + b) // 2
        add(mid)
        if mid - a > 1:
            queue.append((a, mid))
        if b - mid > 1:
            queue.append((mid, b))
    for i in range(n):
        add(i)
    return order


def _suggest_episodes(episodes: list[dict[str, Any]], license_status: str = "") -> dict[str, Any]:
    """Pick studio PASS sessions: all if 1-3 exist, else 4-6 spread episodes totaling ~3-6 h."""
    pool: list[dict[str, Any]] = []
    for i, ep in enumerate(episodes):
        if ep.get("downloaded"):
            continue
        probe = ep.get("probe") or {}
        verdict = str(probe.get("verdict") or "")
        if verdict != "PASS":
            continue
        mins = float(ep.get("minutes") or probe.get("minutes") or 0.0)
        if mins and mins < 8.0:
            continue
        gender = str(probe.get("gender") or "U")
        score = 50.0
        reasons: list[str] = ["studio PASS"]
        if gender == "F":
            score += 20
            reasons.append("female voice for balance")
        elif gender == "M":
            score += 14
            reasons.append("male studio voice")
        if license_status == "ALLOW_CC_COMMERCIAL":
            score += 10
            reasons.append("CC-safe license")
        reasons.append("spread across episode list")
        pool.append({
            "index": i,
            "score": round(score, 2),
            "minutes": mins,
            "gender": gender,
            "verdict": verdict,
            "reasons": reasons,
            "title": ep.get("title") or "",
        })
    picks: list[dict[str, Any]] = []
    if len(pool) <= 3:
        picks = list(pool)
    else:
        total = 0.0
        for idx in _spread_order(len(pool)):
            cand = pool[idx]
            mins = float(cand["minutes"] or 0.0)
            if len(picks) >= SUGGEST_MAX_EPISODES:
                break
            if len(picks) >= 4 and total >= SUGGEST_SWEET_MINUTES:
                break
            if picks and total + mins > SUGGEST_MAX_MINUTES:
                if len(picks) >= 4 or total >= SUGGEST_SWEET_MINUTES:
                    break
                continue
            picks.append(cand)
            total += mins
            if len(picks) >= SUGGEST_MAX_EPISODES:
                break
            if len(picks) >= 4 and total >= SUGGEST_TARGET_MINUTES:
                break
        if len(picks) < 4:
            picked = {p["index"] for p in picks}
            for cand in pool:
                if cand["index"] in picked:
                    continue
                mins = float(cand["minutes"] or 0.0)
                if picks and total + mins > SUGGEST_MAX_MINUTES and total >= SUGGEST_MIN_MINUTES:
                    continue
                picks.append(cand)
                picked.add(cand["index"])
                total += mins
                if len(picks) >= 4 or len(picks) >= SUGGEST_MAX_EPISODES:
                    break
    picks.sort(key=lambda p: p["index"])
    total = sum(float(p["minutes"] or 0.0) for p in picks)
    note = SUGGEST_NOTE if picks else "No studio PASS files yet. Auto-scan quality first; rejects stay unselected."
    return {
        "indexes": [p["index"] for p in picks],
        "picks": picks,
        "suggested_minutes": round(total, 1),
        "note": note,
    }


def _sample_probe_targets(episodes: list[dict[str, Any]], limit: int = PROBE_BATCH) -> list[str]:
    pending = [ep for ep in episodes if ep.get("audio_url") and not ep.get("probe")]
    if len(pending) <= limit:
        return [ep["audio_url"] for ep in pending]
    step = len(pending) / float(limit)
    return [pending[int(i * step)]["audio_url"] for i in range(limit)]


def _register_in_sources_csv(dst_path: Path, show: str, episode: str, gender: str, license_tier: str, license_note: str) -> None:
    PODCAST_DIR.mkdir(parents=True, exist_ok=True)
    existing = {r["file"]: r for r in load_sources(PODCAST_DIR)}
    rel = dst_path.relative_to(PODCAST_DIR).as_posix()
    info = ffprobe(dst_path)
    row = {c: "" for c in SOURCE_COLUMNS}
    row.update(existing.get(rel, {}))
    row["file"] = rel
    row["recording_id"] = row["recording_id"] or f"pod:{slug(dst_path.stem)}"
    row["show"] = show or row["show"] or slug(dst_path.stem)
    row["episode"] = episode or row["episode"]
    if gender in ("M", "F"):
        row["gender"] = gender
    row["style"] = row["style"] or "conversational"
    row["license_tier"] = license_tier or row["license_tier"] or "pending_review"
    row["license_note"] = license_note or row["license_note"]
    row["skip_head_sec"] = row["skip_head_sec"] or "0"
    row["skip_tail_sec"] = row["skip_tail_sec"] or "0"
    row["include"] = "1"
    row["sha256"] = sha256_file(dst_path)
    row.update({k: str(info[k]) for k in ("duration_sec", "sample_rate", "bit_rate_kbps", "channels")})
    existing[rel] = row
    with (PODCAST_DIR / "sources.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SOURCE_COLUMNS)
        w.writeheader()
        for k in sorted(existing.keys()):
            w.writerow(existing[k])


class ProbeReq(BaseModel):
    url: str
    key: str = ""


class RssReq(BaseModel):
    rss_url: str
    limit: int = 25


class ArchiveReq(BaseModel):
    identifier: str
    limit: int = 80


class AddUrlReq(BaseModel):
    url: str
    title: str = ""
    kind: str = "auto"  # auto | rss | audio


class DownloadReq(BaseModel):
    url: str
    key: str = ""
    show: str = ""
    episode: str = ""
    gender: str = ""
    license_tier: str = "pending_review"
    license_note: str = ""


class BatchDownloadReq(BaseModel):
    items: list[DownloadReq]


class ProbeBatchReq(BaseModel):
    urls: list[str]
    key: str = ""
    limit: int = 16


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/api/items")
def api_items() -> dict[str, Any]:
    return _load_all_items()


@app.get("/api/folder")
def api_folder() -> dict[str, Any]:
    return _folder_inventory()


@app.post("/api/scan/archive")
def api_scan_archive(rows: int = 400) -> dict[str, Any]:
    arch = scan_archive_org(rows_limit=rows)
    fields = ["identifier", "title", "creator", "language", "licenseurl", "audio_files", "est_hours", "formats", "downloads", "page_url", "sample_audio_url"]
    _write_csv(SCAN_DIR / "archive_org_cc_persian.csv", arch, fields)
    return {"found": len(arch), "est_hours": round(sum(r["est_hours"] for r in arch), 2)}


@app.post("/api/scan/rss")
def api_scan_rss() -> dict[str, Any]:
    feeds = _load_rss_list(RSS_CSV_DEFAULT, None)
    rss = scan_rss_feeds(feeds)
    fields = ["license_status", "feed", "hours", "episodes", "author", "email", "website", "license_tag", "copyright", "cc_snippet", "url"]
    _write_csv(SCAN_DIR / "rss_license_and_contacts.csv", rss, fields)
    return {"scanned": len(rss), "with_email": sum(1 for r in rss if r["email"])}


@app.post("/api/add")
def api_add(req: AddUrlReq) -> dict[str, Any]:
    u = _validate_http_url(req.url)
    kind = req.kind
    if kind == "auto":
        low = u.lower()
        kind = "audio" if any(low.split("?")[0].endswith(ext) for ext in (".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus")) else "rss"
    state = _load_state()
    if kind == "rss":
        info = _parse_rss_episodes(u, limit=5)
        key = f"rss:{hashlib.sha1(u.encode()).hexdigest()[:12]}"
        item = {
            "key": key, "source": "rss", "title": req.title or info["show"], "creator": "",
            "hours": 0.0, "minutes": 0.0, "episodes": len(info["episodes"]), "license_status": info["license_status"],
            "license_note": info["license_note"], "email": info["email"], "page_url": u,
            "audio_url": "", "rss_url": u, "formats": "rss",
        }
    else:
        key = f"audio:{hashlib.sha1(u.encode()).hexdigest()[:12]}"
        item = {
            "key": key, "source": "archive", "title": req.title or Path(urllib.parse.urlparse(u).path).name or u,
            "creator": "Custom URL", "hours": 0.0, "minutes": 0.0, "episodes": 1, "license_status": "UNKNOWN",
            "license_note": u, "email": "", "page_url": u, "audio_url": u, "rss_url": "", "formats": "direct",
        }
    state["custom_items"] = [x for x in state.get("custom_items", []) if x["key"] != key]
    state["custom_items"].append(item)
    _save_state(state)
    return {"added": item}


@app.post("/api/archive/files")
def api_archive_files(req: ArchiveReq) -> dict[str, Any]:
    ident = re.sub(r"[^0-9A-Za-z._-]", "", (req.identifier or "").strip())
    if not ident:
        raise HTTPException(status_code=400, detail="Invalid Archive.org identifier")
    url = f"https://archive.org/metadata/{urllib.parse.quote(ident)}"
    meta = json.loads(_fetch_bytes(url, timeout=20.0).decode("utf-8", errors="replace"))
    state = _load_state()
    probes = state.get("probes", {})
    downloads = state.get("downloads", {})
    files = []
    for f in meta.get("files") or []:
        name = str(f.get("name") or "")
        if f.get("source") == "original" and name.lower().endswith((".flac", ".wav", ".mp3", ".m4a", ".ogg", ".opus")):
            aurl = f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"
            sec = _parse_duration_sec(f.get("length"))
            probe = probes.get(aurl)
            if not sec and probe:
                sec = float(probe.get("duration_sec") or 0.0)
            files.append({
                "title": name,
                "audio_url": aurl,
                "duration": str(f.get("length") or ""),
                "duration_sec": sec,
                "minutes": _minutes(sec),
                "pub_date": str(f.get("format") or ""),
                "probe": probe,
                "downloaded": _existing_download(aurl, downloads),
            })
            if len(files) >= req.limit:
                break
    return {
        "identifier": ident,
        "episodes": files,
        "total_minutes": round(sum(float(f.get("minutes") or 0.0) for f in files), 1),
        "suggestion": _suggest_episodes(files, "ALLOW_CC_COMMERCIAL"),
        "probe_targets": _sample_probe_targets(files, PROBE_BATCH),
    }


@app.post("/api/rss/episodes")
def api_rss_episodes(req: RssReq) -> dict[str, Any]:
    u = _validate_http_url(req.rss_url)
    data = _parse_rss_episodes(u, limit=req.limit)
    state = _load_state()
    probes = state.get("probes", {})
    downloads = state.get("downloads", {})
    for ep in data["episodes"]:
        ep["probe"] = probes.get(ep["audio_url"])
        if not ep.get("duration_sec") and ep["probe"]:
            ep["duration_sec"] = float(ep["probe"].get("duration_sec") or 0.0)
            ep["minutes"] = _minutes(ep["duration_sec"])
        ep["downloaded"] = _existing_download(ep["audio_url"], downloads)
    data["total_minutes"] = round(sum(float(ep.get("minutes") or 0.0) for ep in data["episodes"]), 1)
    data["suggestion"] = _suggest_episodes(data["episodes"], data.get("license_status") or "")
    data["probe_targets"] = _sample_probe_targets(data["episodes"], PROBE_BATCH)
    return data


@app.post("/api/probe")
def api_probe(req: ProbeReq) -> dict[str, Any]:
    u = _validate_http_url(req.url)
    res = _probe_audio_url(u)
    state = _load_state()
    state.setdefault("probes", {})[u] = res
    if req.key:
        state["probes"][req.key] = res
    _save_state(state)
    return res


@app.post("/api/probe/batch")
def api_probe_batch(req: ProbeBatchReq) -> dict[str, Any]:
    urls = []
    for raw in req.urls[: max(1, min(req.limit, 20))]:
        urls.append(_validate_http_url(raw))
    state = _load_state()
    probes = state.setdefault("probes", {})
    results = []
    for u in urls:
        if u in probes:
            results.append({"url": u, "probe": probes[u], "cached": True})
            continue
        try:
            res = _probe_audio_url(u)
            probes[u] = res
            results.append({"url": u, "probe": res, "cached": False})
        except HTTPException as exc:
            results.append({"url": u, "error": str(exc.detail), "cached": False})
        except Exception as exc:
            results.append({"url": u, "error": str(exc), "cached": False})
    if req.key and results:
        last_ok = next((r["probe"] for r in reversed(results) if r.get("probe")), None)
        if last_ok:
            probes[req.key] = last_ok
    _save_state(state)
    return {"results": results, "probed": sum(1 for r in results if r.get("probe"))}


@app.get("/api/preview/{filename}")
def api_preview(filename: str) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{16}\.wav", filename):
        raise HTTPException(status_code=400, detail="Invalid preview id")
    p = PREVIEW_DIR / filename
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Preview not found")
    return FileResponse(p, media_type="audio/wav")


def _download_one(req: DownloadReq) -> dict[str, Any]:
    u = _validate_http_url(req.url)
    PODCAST_DIR.mkdir(parents=True, exist_ok=True)
    parsed = urllib.parse.urlparse(u)
    orig_name = Path(urllib.parse.unquote(parsed.path)).name
    ext = Path(orig_name).suffix.lower()
    if ext not in AUDIO_SAVE_EXTS:
        ext = ".mp3"
    h = _url_hash(u)
    existing = _existing_download(u, _load_state().get("downloads", {}))
    if existing:
        info = ffprobe(Path(existing["path"]))
        existing["minutes"] = _minutes(info.get("duration_sec") or 0.0)
        existing["duration_sec"] = info.get("duration_sec") or 0.0
        existing["already_present"] = True
        return existing
    stem = slug(Path(orig_name).stem) or slug(req.episode) or slug(req.show) or "audio"
    show_dir = SCOUT_DIR / (slug(req.show) or "misc")
    show_dir.mkdir(parents=True, exist_ok=True)
    dst = show_dir / f"{stem}_{h}{ext}"
    tmp = dst.with_suffix(ext + ".partial")
    http_req = urllib.request.Request(u, headers={"User-Agent": UA})
    try:
        with _urlopen(http_req, timeout=180) as resp, tmp.open("wb") as out_f:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise HTTPException(status_code=502, detail=f"Download failed: {exc}") from exc
    tmp.replace(dst)
    _register_in_sources_csv(dst, req.show, req.episode or Path(orig_name).stem, req.gender, req.license_tier, req.license_note or u)
    info = ffprobe(dst)
    rec = {
        "file": dst.relative_to(PODCAST_DIR).as_posix(),
        "path": str(dst),
        "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        "duration_sec": info.get("duration_sec") or 0.0,
        "minutes": _minutes(info.get("duration_sec") or 0.0),
        "already_present": False,
    }
    state = _load_state()
    state.setdefault("downloads", {})[u] = rec
    _save_state(state)
    return rec


@app.post("/api/download")
def api_download(req: DownloadReq) -> dict[str, Any]:
    rec = _download_one(req)
    rec["folder"] = _folder_inventory()
    return rec


@app.post("/api/download/batch")
def api_download_batch(req: BatchDownloadReq) -> dict[str, Any]:
    saved, failed = [], []
    for item in req.items:
        try:
            saved.append(_download_one(item))
        except HTTPException as exc:
            failed.append({"url": item.url, "error": str(exc.detail)})
        except Exception as exc:
            failed.append({"url": item.url, "error": str(exc)})
    folder = _folder_inventory()
    return {
        "saved": saved,
        "failed": failed,
        "saved_count": len(saved),
        "failed_count": len(failed),
        "saved_minutes": round(sum(float(x.get("minutes") or 0.0) for x in saved), 1),
        "folder": folder,
    }


KAGGLE_QUEUE_PATH = SCAN_DIR / "kaggle_queue.json"


def _load_kaggle_queue() -> list[dict[str, Any]]:
    if KAGGLE_QUEUE_PATH.is_file():
        try:
            data = json.loads(KAGGLE_QUEUE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _save_kaggle_queue(items: list[dict[str, Any]]) -> None:
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    tmp = KAGGLE_QUEUE_PATH.with_suffix(".json.partial")
    tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(KAGGLE_QUEUE_PATH)


@app.get("/api/kaggle-queue")
def api_kaggle_queue() -> dict[str, Any]:
    q = _load_kaggle_queue()
    return {
        "items": q,
        "count": len(q),
        "total_minutes": round(sum(float(x.get("minutes") or 0.0) for x in q), 1),
        "path": str(KAGGLE_QUEUE_PATH),
    }


@app.post("/api/kaggle-queue/add")
def api_kaggle_queue_add(req: BatchDownloadReq) -> dict[str, Any]:
    q = _load_kaggle_queue()
    seen = {str(x.get("url") or "") for x in q}
    state = _load_state()
    probes = state.get("probes", {})
    added = 0
    for item in req.items:
        u = _validate_http_url(item.url)
        if u in seen:
            continue
        p = probes.get(u) or {}
        q.append({
            "url": u,
            "show": item.show,
            "episode": item.episode,
            "gender": item.gender or p.get("gender") or "",
            "license_tier": item.license_tier or "pending_review",
            "license_note": item.license_note or u,
            "minutes": float(p.get("minutes") or 0.0),
        })
        seen.add(u)
        added += 1
    _save_kaggle_queue(q)
    return {"added": added, "count": len(q), "total_minutes": round(sum(float(x.get("minutes") or 0.0) for x in q), 1)}


@app.post("/api/kaggle-queue/clear")
def api_kaggle_queue_clear() -> dict[str, Any]:
    _save_kaggle_queue([])
    return {"count": 0}


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Pashmak Studio Scout — Persian Audio QA & Downloader</title>
<style>
  :root { --bg:#0b0f14; --card:#131922; --card2:#19212c; --bd:#283240; --tx:#e6edf3; --mu:#8b98a9; --ac:#58a6ff; --gn:#3fb950; --am:#d29922; --rd:#f85149; --pk:#f778ba; }
  * { box-sizing:border-box; }
  body { margin:0; padding:22px; background:var(--bg); color:var(--tx); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .wrap { max-width:1320px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:flex-start; gap:14px; flex-wrap:wrap; margin-bottom:16px; }
  h1 { margin:0; font-size:22px; }
  .sub { color:var(--mu); font-size:13px; margin-top:3px; }
  .actions { display:flex; gap:8px; flex-wrap:wrap; }
  button { cursor:pointer; border:1px solid var(--bd); background:var(--card2); color:var(--tx); padding:7px 12px; border-radius:8px; font-size:13px; font-weight:600; transition:.12s; }
  button:hover { border-color:var(--ac); color:#fff; }
  button.primary { background:#1f6feb; border-color:#388bfd; color:#fff; }
  button.green { background:#238636; border-color:#2ea043; color:#fff; }
  button.purple { background:#6e40c9; border-color:#8957e5; color:#fff; }
  button:disabled { opacity:.5; cursor:wait; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px; margin-bottom:14px; }
  .kpi { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px 14px; }
  .kpi .lbl { font-size:11px; color:var(--mu); text-transform:uppercase; letter-spacing:.5px; }
  .kpi .val { font-size:24px; font-weight:700; margin-top:2px; }
  .bar-row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:10px 12px; margin-bottom:14px; }
  input, select { background:#0b0f14; border:1px solid var(--bd); color:var(--tx); padding:7px 10px; border-radius:8px; font-size:13px; }
  input.grow { flex:1; min-width:220px; }
  .tabs { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
  .tab { padding:6px 12px; border-radius:999px; border:1px solid var(--bd); background:var(--card); color:var(--mu); font-size:12px; font-weight:600; cursor:pointer; }
  .tab.active { background:#1f6feb; border-color:#388bfd; color:#fff; }
  .list { display:flex; flex-direction:column; gap:10px; }
  .item { background:var(--card); border:1px solid var(--bd); border-radius:11px; padding:14px 16px; }
  .item-head { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; align-items:flex-start; }
  .title { font-size:15px; font-weight:700; }
  .fa { font-family:"Vazirmatn","Tahoma",sans-serif; }
  .meta { color:var(--mu); font-size:12px; margin-top:4px; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; background:#21262d; color:var(--tx); }
  .b-pass { background:#133a20; color:#56d364; }
  .b-border { background:#3d2b0d; color:#e3b341; }
  .b-reject { background:#44181b; color:#ff7b72; }
  .b-cc { background:#133a20; color:#56d364; }
  .b-rss { background:#1c2d45; color:#79c0ff; }
  .b-yt { background:#3d1b2e; color:#ff9bce; }
  .b-m { background:#1f3a5f; color:#79c0ff; }
  .b-f { background:#4a1d3a; color:#ff9bce; }
  .probe-box { margin-top:10px; padding:10px 12px; background:var(--card2); border:1px solid var(--bd); border-radius:9px; display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; }
  .metrics { display:flex; gap:8px; flex-wrap:wrap; align-items:center; font-size:12px; }
  .pill { background:#0b0f14; border:1px solid var(--bd); padding:2px 8px; border-radius:999px; }
  .episodes { margin-top:12px; border-top:1px solid var(--bd); padding-top:10px; display:flex; flex-direction:column; gap:8px; }
  .ep { background:#0f141c; border:1px solid var(--bd); border-radius:8px; padding:10px 12px; }
  .ep-top { display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; align-items:center; }
  .mins { color:#fff; font-weight:800; background:#1f3a5f; border:1px solid #388bfd; padding:2px 8px; border-radius:999px; font-size:12px; }
  .folder { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px 14px; margin-bottom:14px; }
  .folder table { width:100%; border-collapse:collapse; font-size:12px; }
  .folder th, .folder td { text-align:left; padding:5px 6px; border-bottom:1px solid var(--bd); }
  .folder th { color:var(--mu); font-weight:600; }
  .ep input[type=checkbox] { width:16px; height:16px; }
  audio { height:32px; width:260px; max-width:100%; }
  #toast { position:fixed; bottom:18px; right:18px; background:#1f6feb; color:#fff; padding:10px 16px; border-radius:10px; font-weight:600; display:none; box-shadow:0 8px 24px rgba(0,0,0,.45); z-index:99; }
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.65); display:none; align-items:center; justify-content:center; z-index:90; padding:16px; }
  .modal { background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:18px; max-width:640px; width:100%; }
  textarea { width:100%; min-height:210px; background:#0b0f14; color:var(--tx); border:1px solid var(--bd); border-radius:8px; padding:10px; font:13px/1.7 "Vazirmatn","Tahoma",sans-serif; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Pashmak Studio Scout</h1>
      <div class="sub">Auto-scan studio quality, suggest a small diverse set, then save only those files into <code>podcast-data/scout/</code></div>
    </div>
    <div class="actions">
      <button class="purple" id="kqBtn" onclick="openKaggleModal()">Kaggle Queue (0)</button>
      <button class="primary" onclick="runScan('archive', this)">Scan Archive.org (CC-BY/CC0/PD)</button>
      <button onclick="runScan('rss', this)">Re-Scan 77 Persian RSS Feeds</button>
      <button onclick="loadItems()">Refresh</button>
    </div>
  </header>

  <div class="kpis" id="kpis"></div>
  <div class="folder" id="folderBox"></div>

  <div class="bar-row">
    <input class="grow" id="addUrl" placeholder="Paste ANY Persian RSS feed URL or direct MP3/M4A/FLAC URL to check quality & download..." />
    <input id="addTitle" placeholder="Optional label" style="width:170px" />
    <button class="primary" onclick="addCustomUrl()">+ Add &amp; Inspect</button>
  </div>

  <div class="bar-row">
    <input class="grow" id="q" placeholder="Filter by title, host, email, license..." oninput="render()" />
    <select id="licFilter" onchange="render()">
      <option value="all">All Licenses</option>
      <option value="ALLOW_CC_COMMERCIAL">CC-BY / CC0 / PD Safe</option>
      <option value="email">Has Creator Email</option>
    </select>
    <select id="qaFilter" onchange="render()">
      <option value="all">All QA States</option>
      <option value="PASS">Studio PASS</option>
      <option value="BORDERLINE">Borderline</option>
      <option value="REJECT">Reject</option>
      <option value="unchecked">Unchecked</option>
    </select>
  </div>

  <div class="tabs" id="tabs"></div>
  <div class="list" id="list"></div>
</div>

<div id="toast"></div>

<div class="modal-bg" id="kaggleModal" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
      <strong>Kaggle 2x T4 Queue (Notebook 11 Cell 1)</strong>
      <button onclick="document.getElementById('kaggleModal').style.display='none'">Close</button>
    </div>
    <div class="sub" id="kaggleMeta" style="margin-bottom:8px"></div>
    <textarea id="kaggleCode" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px" dir="ltr"></textarea>
    <div style="margin-top:10px;display:flex;gap:8px;justify-content:space-between;flex-wrap:wrap">
      <button onclick="clearKaggleQueue()">Clear Queue</button>
      <div style="display:flex;gap:8px">
        <button class="primary" onclick="copyKaggleCode()">Copy KAGGLE_URLS for Cell 1</button>
      </div>
    </div>
  </div>
</div>

<div class="modal-bg" id="emailModal" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
      <strong>Creator License Outreach Template</strong>
      <button onclick="document.getElementById('emailModal').style.display='none'">Close</button>
    </div>
    <div class="sub" id="emailMeta" style="margin-bottom:8px"></div>
    <textarea id="emailBody" dir="rtl"></textarea>
    <div style="margin-top:10px;display:flex;gap:8px;justify-content:flex-end">
      <button class="primary" onclick="copyEmail()">Copy Message</button>
    </div>
  </div>
</div>

<script>
let DATA = { items: [] };
let TAB = 'all';
const EP_CACHE = {};

function toast(msg, ms=3200) {
  const t = document.getElementById('toast');
  t.textContent = msg; t.style.display = 'block';
  clearTimeout(window._tt); window._tt = setTimeout(() => t.style.display = 'none', ms);
}

function esc(s) { return String(s||'').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m])); }

async function loadItems() {
  const r = await fetch('/api/items');
  DATA = await r.json();
  renderKpis();
  renderTabs();
  render();
  refreshKaggleBadge();
}

async function refreshKaggleBadge() {
  try {
    const r = await fetch('/api/kaggle-queue');
    const q = await r.json();
    const b = document.getElementById('kqBtn');
    if (b) b.textContent = `Kaggle Queue (${q.count||0}${q.total_minutes ? ' · '+q.total_minutes+'m' : ''})`;
  } catch (e) {}
}

function renderKpis() {
  const items = DATA.items || [];
  const cc = items.filter(x => x.license_status === 'ALLOW_CC_COMMERCIAL').length;
  const emails = items.filter(x => x.email).length;
  const pass = items.filter(x => x.probe && x.probe.verdict === 'PASS').length;
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="lbl">Total Leads</div><div class="val">${items.length}</div></div>
    <div class="kpi"><div class="lbl">Commercial-Safe CC</div><div class="val" style="color:var(--gn)">${cc}</div></div>
    <div class="kpi"><div class="lbl">RSS w/ Host Email</div><div class="val" style="color:var(--ac)">${emails}</div></div>
    <div class="kpi"><div class="lbl">Probed Studio PASS</div><div class="val" style="color:var(--gn)">${pass} <span class="sub">/ ${DATA.probed_count||0}</span></div></div>
    <div class="kpi"><div class="lbl">In podcast-data/</div><div class="val">${DATA.downloaded_count||0} <span class="sub">files</span></div></div>
    <div class="kpi"><div class="lbl">Scout folder</div><div class="val" style="color:var(--gn)">${DATA.scout_count||0} <span class="sub">/ ${DATA.scout_minutes||0} min</span></div></div>
  `;
  renderFolder();
}

function fmtMin(sec, minutes) {
  const m = (minutes || minutes === 0) ? Number(minutes) : (Number(sec||0) / 60);
  if (!m) return '';
  return m >= 60 ? `${m.toFixed(1)} min (${(m/60).toFixed(2)} h)` : `${m.toFixed(1)} min`;
}

function renderFolder() {
  const folder = DATA.folder || { files: [] };
  const rows = (folder.files || []).slice(0, 12).map(f =>
    `<tr><td>${esc(f.file)}</td><td><strong>${fmtMin(f.duration_sec, f.minutes)}</strong></td><td>${esc(f.sample_rate)} Hz</td><td>${esc(f.bit_rate_kbps)} kbps</td></tr>`
  ).join('');
  document.getElementById('folderBox').innerHTML = `
    <div style="display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:8px">
      <strong>podcast-data/ folder</strong>
      <span class="sub">${folder.file_count||0} files · <strong>${folder.total_minutes||0} min</strong> · scout ${folder.scout_count||0} files / ${folder.scout_minutes||0} min</span>
    </div>
    <div class="sub" style="margin-bottom:8px">${esc(folder.scout_dir || DATA.scout_dir || '')}</div>
    <table><thead><tr><th>File</th><th>Minutes</th><th>Rate</th><th>Bitrate</th></tr></thead>
    <tbody>${rows || '<tr><td colspan="4">No audio in the folder yet.</td></tr>'}</tbody></table>
    ${(folder.files||[]).length > 12 ? `<div class="sub" style="margin-top:6px">Showing longest 12 of ${folder.files.length} files.</div>` : ''}
  `;
}

function renderTabs() {
  const items = DATA.items || [];
  const counts = { all: items.length, archive:0, rss:0, youtube:0, downloaded:0 };
  items.forEach(x => { if(counts[x.source]!==undefined) counts[x.source]++; if(x.downloaded) counts.downloaded++; });
  const defs = [
    ['all', `All (${counts.all})`],
    ['archive', `Archive.org CC (${counts.archive})`],
    ['rss', `Persian RSS Podcasts (${counts.rss})`],
    ['youtube', `YouTube CC-BY (${counts.youtube})`],
    ['downloaded', `Downloaded (${counts.downloaded})`],
  ];
  document.getElementById('tabs').innerHTML = defs.map(([k, lbl]) =>
    `<div class="tab ${TAB===k?'active':''}" onclick="TAB='${k}';renderTabs();render()">${lbl}</div>`
  ).join('');
}

function probeHtml(p) {
  if (!p) return '';
  const cls = p.verdict === 'PASS' ? 'b-pass' : (p.verdict === 'BORDERLINE' ? 'b-border' : 'b-reject');
  const gcls = p.gender === 'M' ? 'b-m' : (p.gender === 'F' ? 'b-f' : '');
  const notes = [...(p.fails||[]), ...(p.warns||[])].join(' · ');
  return `<div class="probe-box">
    <div class="metrics">
      <span class="badge ${cls}">STUDIO ${p.verdict}</span>
      <span class="badge ${gcls}">${p.gender} ${p.f0_hz ? '('+p.f0_hz+' Hz)' : ''}</span>
      <span class="pill">BW: <strong>${p.bandwidth_khz} kHz</strong></span>
      <span class="pill">Per: <strong>${p.periodicity}</strong></span>
      <span class="pill">HNR: <strong>${p.hnr}</strong></span>
      <span class="pill">SNR: <strong>${p.snr_proxy_db} dB</strong></span>
      <span class="pill">${p.sample_rate||'?'} Hz · ${p.bit_rate_kbps||'?'} kbps · @${p.seek_sec}s</span>
      ${p.duration_sec ? `<span class="mins">${fmtMin(p.duration_sec, p.minutes)}</span>` : ''}
      ${notes ? `<span style="color:${p.verdict==='REJECT'?'var(--rd)':'var(--am)'}">${esc(notes)}</span>` : ''}
    </div>
    <audio controls preload="none" src="${esc(p.preview_url)}"></audio>
  </div>`;
}

function render() {
  const q = (document.getElementById('q').value || '').toLowerCase().trim();
  const lf = document.getElementById('licFilter').value;
  const qf = document.getElementById('qaFilter').value;
  const list = (DATA.items || []).filter(x => {
    if (TAB === 'downloaded' && !x.downloaded) return false;
    if (TAB !== 'all' && TAB !== 'downloaded' && x.source !== TAB) return false;
    if (lf === 'ALLOW_CC_COMMERCIAL' && x.license_status !== 'ALLOW_CC_COMMERCIAL') return false;
    if (lf === 'email' && !x.email) return false;
    if (qf === 'unchecked' && x.probe) return false;
    if (['PASS','BORDERLINE','REJECT'].includes(qf) && (!x.probe || x.probe.verdict !== qf)) return false;
    if (q) {
      const hay = `${x.title} ${x.creator} ${x.email} ${x.license_note} ${x.rss_url} ${x.page_url}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  document.getElementById('list').innerHTML = list.slice(0, 120).map(x => {
    const srcCls = x.source === 'archive' ? 'b-cc' : (x.source === 'rss' ? 'b-rss' : 'b-yt');
    const licCls = x.license_status === 'ALLOW_CC_COMMERCIAL' ? 'b-cc' : '';
    const eps = EP_CACHE[x.rss_url];
    return `<div class="item" id="card-${esc(x.key)}">
      <div class="item-head">
        <div>
          <div class="title fa">${esc(x.title)}</div>
          <div class="meta">
            <span class="badge ${srcCls}">${esc(x.source.toUpperCase())}</span>
            <span class="badge ${licCls}">${esc(x.license_status)}</span>
            ${x.minutes ? `<span class="mins">${fmtMin(0, x.minutes)}</span>` : (x.hours ? `<span class="mins">${fmtMin(x.hours*3600, x.hours*60)}</span>` : '')}
            ${x.sample_minutes ? `<span>sample ${fmtMin(0, x.sample_minutes)}</span>` : ''}
            ${x.episodes ? `<span>${x.episodes} eps/files</span>` : ''}
            ${x.creator ? `<span>Host: <strong>${esc(x.creator)}</strong></span>` : ''}
            ${x.email ? `<span>Email: <code>${esc(x.email)}</code></span>` : ''}
            ${x.license_note ? `<span title="${esc(x.license_note)}">${esc(x.license_note.slice(0,70))}</span>` : ''}
            ${x.page_url ? `<a href="${esc(x.page_url)}" target="_blank" style="color:var(--ac)">Open Source ↗</a>` : ''}
          </div>
        </div>
        <div class="actions">
          ${x.audio_url ? `<button class="primary" onclick='probeUrl(${JSON.stringify(x.audio_url)}, ${JSON.stringify(x.key)}, this)'>Check Quality (20s)</button>` : ''}
          ${x.source === 'archive' && x.key.startsWith('archive:') && x.episodes > 1 ? `<button onclick='loadArchiveFiles(${JSON.stringify(x.key.slice(8))}, ${JSON.stringify(x.key)}, this)'>${EP_CACHE[x.key] ? "Hide Files" : "Browse "+x.episodes+" Files"}</button>` : ''}
          ${x.audio_url ? `<button class="green" onclick='downloadAudio(${JSON.stringify({url:x.audio_url, key:x.key, show:x.title, episode:x.title, gender:(x.probe&&x.probe.gender)||"", license_tier:x.license_status==="ALLOW_CC_COMMERCIAL"?"tier_a_owned_clean":"pending_review", license_note:x.license_note||x.page_url})}, this)'>${x.downloaded ? "In folder ("+(x.downloaded.minutes||'?')+" min)" : "Save to scout/"}</button>` : ''}
          ${x.rss_url ? `<button class="primary" onclick='loadEpisodes(${JSON.stringify(x.rss_url)}, ${JSON.stringify(x.key)}, this)'>${eps ? "Hide Episodes" : "Browse & Check Episodes"}</button>` : ''}
          ${x.email ? `<button onclick='openEmail(${JSON.stringify(x.title)}, ${JSON.stringify(x.email)})'>License Email</button>` : ''}
        </div>
      </div>
      ${probeHtml(x.probe)}
      ${eps ? renderEpisodes(x, eps, x.rss_url) : ''}
      ${EP_CACHE[x.key] ? renderEpisodes(x, EP_CACHE[x.key], x.key) : ''}
    </div>`;
  }).join('') || '<div class="item">No items match your filters. Click "Scan Archive.org" or paste an RSS URL above.</div>';
}

function episodePayload(parent, ep) {
  return {url:ep.audio_url, key:parent.key, show:parent.title, episode:ep.title, gender:(ep.probe&&ep.probe.gender)||"", license_tier:parent.license_status==="ALLOW_CC_COMMERCIAL"?"tier_a_owned_clean":"pending_review", license_note:parent.license_note||parent.rss_url||parent.page_url};
}

function renderEpisodes(parent, data, cacheKey) {
  const totalMin = data.total_minutes || data.episodes.reduce((s, ep) => s + Number(ep.minutes || (ep.probe && ep.probe.minutes) || 0), 0);
  const sug = data.suggestion || { indexes: [], note: '', suggested_minutes: 0 };
    const sugSet = new Set(sug.indexes || []);
    return `<div class="episodes">
    <div class="sub">Showing ${data.episodes.length} files/episodes · <strong>${Number(totalMin||0).toFixed(1)} min</strong> listed. ${esc(sug.note || '')} Suggested: <strong>${(sug.indexes||[]).length} files / ${sug.suggested_minutes||0} min</strong>.</div>
    <div class="actions" style="margin:8px 0">
      <button class="primary" onclick='autoScanShow(${JSON.stringify(cacheKey)}, ${JSON.stringify(parent.key)}, this)'>Auto-scan quality</button>
      <button onclick='selectSuggested(${JSON.stringify(cacheKey)})'>Select suggested</button>
      <button onclick='toggleEpisodeChecks(${JSON.stringify(cacheKey)}, false)'>Clear</button>
      <button class="green" onclick='downloadSuggested(${JSON.stringify(cacheKey)}, ${JSON.stringify(parent.key)}, this)'>Save suggested to scout/</button>
      <button class="green" onclick='downloadSelected(${JSON.stringify(cacheKey)}, ${JSON.stringify(parent.key)}, this)'>Save selected to scout/</button>
      <button class="purple" onclick='queueSuggestedForKaggle(${JSON.stringify(cacheKey)}, ${JSON.stringify(parent.key)}, this)'>Queue suggested for Kaggle</button>
      <button class="purple" onclick='queueSelectedForKaggle(${JSON.stringify(cacheKey)}, ${JSON.stringify(parent.key)}, this)'>Queue selected for Kaggle</button>
    </div>
    ${data.episodes.map((ep, i) => {
      const mins = ep.minutes || (ep.probe && ep.probe.minutes) || 0;
      const suggested = sugSet.has(i);
      return `
      <div class="ep" style="${suggested ? 'border-color:#3fb950' : ''}">
        <div class="ep-top">
          <div style="display:flex;gap:8px;align-items:flex-start">
            <input type="checkbox" class="ep-check" data-cache="${esc(cacheKey)}" data-idx="${i}" />
            <div>
              <strong class="fa">${esc(ep.title)}</strong>
              ${suggested ? '<span class="badge b-pass" style="margin-left:8px">SUGGESTED</span>' : ''}
              <span class="mins" style="margin-left:8px">${mins ? fmtMin(ep.duration_sec, mins) : 'minutes unknown'}</span>
              <span class="sub" style="margin-left:8px">${esc(ep.pub_date)}</span>
            </div>
          </div>
          <div class="actions">
            <button class="primary" onclick='probeEpisode(${JSON.stringify(cacheKey)}, ${i}, ${JSON.stringify(parent.key)}, this)'>Check Quality (20s)</button>
            <button class="green" onclick='downloadAudio(${JSON.stringify(episodePayload(parent, ep))}, this)'>${ep.downloaded ? "In folder ("+(ep.downloaded.minutes||mins||'?')+" min)" : "Save to scout/"}</button>
          </div>
        </div>
        ${probeHtml(ep.probe)}
      </div>`;
    }).join('')}
  </div>`;
}

function toggleEpisodeChecks(cacheKey, on) {
  document.querySelectorAll('.ep-check').forEach(el => { if (el.dataset.cache === cacheKey) el.checked = on; });
}

function selectedEpisodePayloads(cacheKey, parentKey) {
  const parent = (DATA.items || []).find(x => x.key === parentKey) || { key: parentKey, title: '', license_status: '', license_note: '', rss_url: '', page_url: '' };
  const data = EP_CACHE[cacheKey];
  if (!data) return [];
  const picked = [];
  document.querySelectorAll('.ep-check').forEach(el => {
    if (el.dataset.cache === cacheKey && el.checked) {
      const ep = data.episodes[Number(el.dataset.idx)];
      if (ep) picked.push(episodePayload(parent, ep));
    }
  });
  return picked;
}

async function loadArchiveFiles(ident, parentKey, btn) {
  if (EP_CACHE[parentKey]) { delete EP_CACHE[parentKey]; render(); return; }
  btn.disabled = true; toast('Loading Archive.org audio files...');
  try {
    const r = await fetch('/api/archive/files', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({identifier:ident, limit:80}) });
    if (!r.ok) throw new Error(await r.text());
    EP_CACHE[parentKey] = await r.json();
    render();
    await autoScanShow(parentKey, parentKey);
  } catch (e) { toast('Archive files error: ' + e.message); }
  finally { btn.disabled = false; }
}

async function runScan(which, btn) {
  btn.disabled = true; toast(`Scanning ${which}...`);
  try {
    const r = await fetch(`/api/scan/${which}`, { method: 'POST' });
    const d = await r.json();
    toast(which === 'archive' ? `Archive.org: ${d.found} CC items (~${d.est_hours} h)` : `RSS: scanned ${d.scanned} feeds (${d.with_email} emails)`);
    await loadItems();
  } catch (e) { toast('Scan failed: ' + e); }
  finally { btn.disabled = false; }
}

async function addCustomUrl() {
  const url = document.getElementById('addUrl').value.trim();
  if (!url) return;
  const title = document.getElementById('addTitle').value.trim();
  toast('Inspecting URL...');
  const r = await fetch('/api/add', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({url, title}) });
  if (!r.ok) { toast('Error: ' + (await r.text())); return; }
  document.getElementById('addUrl').value = '';
  document.getElementById('addTitle').value = '';
  toast('Added to top of list!');
  await loadItems();
}

async function loadEpisodes(rssUrl, key, btn) {
  if (EP_CACHE[rssUrl]) { delete EP_CACHE[rssUrl]; render(); return; }
  btn.disabled = true; toast('Fetching RSS episodes...');
  try {
    const r = await fetch('/api/rss/episodes', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({rss_url:rssUrl, limit:40}) });
    if (!r.ok) throw new Error(await r.text());
    EP_CACHE[rssUrl] = await r.json();
    render();
    await autoScanShow(rssUrl, key);
  } catch (e) { toast('RSS error: ' + e.message); }
  finally { btn.disabled = false; }
}

async function probeUrl(url, key, btn) {
  btn.disabled = true; toast('Sampling 20s & running Studio QA...');
  try {
    const r = await fetch('/api/probe', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({url, key}) });
    if (!r.ok) throw new Error(await r.text());
    const p = await r.json();
    toast(`Studio ${p.verdict}: ${fmtMin(p.duration_sec, p.minutes)} · BW ${p.bandwidth_khz} kHz · Per ${p.periodicity} · HNR ${p.hnr} · ${p.gender}`);
    await loadItems();
  } catch (e) { toast('Probe failed: ' + e.message); }
  finally { btn.disabled = false; }
}

async function probeEpisode(rssUrl, idx, parentKey, btn) {
  const ep = EP_CACHE[rssUrl].episodes[idx];
  btn.disabled = true; toast('Sampling 20s & running Studio QA...');
  try {
    const r = await fetch('/api/probe', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({url:ep.audio_url, key:parentKey}) });
    if (!r.ok) throw new Error(await r.text());
    ep.probe = await r.json();
    const pItem = DATA.items.find(x => x.key === parentKey);
    if (pItem) pItem.probe = ep.probe;
    ep.minutes = ep.probe.minutes || (ep.probe.duration_sec ? ep.probe.duration_sec/60 : ep.minutes);
    ep.duration_sec = ep.probe.duration_sec || ep.duration_sec;
    toast(`Studio ${ep.probe.verdict}: ${fmtMin(ep.probe.duration_sec, ep.probe.minutes)} · BW ${ep.probe.bandwidth_khz} kHz · Per ${ep.probe.periodicity} · HNR ${ep.probe.hnr}`);
    const cache = EP_CACHE[rssUrl] || EP_CACHE[parentKey];
    if (cache) cache.suggestion = suggestFromEpisodes(cache.episodes, (DATA.items.find(x => x.key === parentKey)||{}).license_status);
    renderKpis(); render();
  } catch (e) { toast('Probe failed: ' + e.message); }
  finally { btn.disabled = false; }
}

async function downloadAudio(payload, btn) {
  btn.disabled = true; toast('Saving full audio into podcast-data/scout/ ...');
  try {
    const r = await fetch('/api/download', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    toast(`${d.already_present ? 'Already in folder' : 'Saved'} ${d.file} · ${fmtMin(d.duration_sec, d.minutes)} · ${d.size_mb} MB`);
    await loadItems();
  } catch (e) { toast('Save failed: ' + e.message); }
  finally { btn.disabled = false; }
}

async function downloadBatch(payloads, btn) {
  if (!payloads.length) { toast('No files selected.'); return; }
  btn.disabled = true; toast(`Saving ${payloads.length} files into podcast-data/scout/ ...`);
  try {
    const r = await fetch('/api/download/batch', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({items: payloads}) });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    toast(`Saved ${d.saved_count} files · ${d.saved_minutes} min` + (d.failed_count ? ` · ${d.failed_count} failed` : ''));
    await loadItems();
  } catch (e) { toast('Batch save failed: ' + e.message); }
  finally { btn.disabled = false; }
}

async function downloadSelected(cacheKey, parentKey, btn) {
  await downloadBatch(selectedEpisodePayloads(cacheKey, parentKey), btn);
}

const SUGGEST_NOTE = 'Suggested 4–6 studio PASS sessions (~3–6 h) from this show; aim for 10–15+ distinct hosts overall, balanced M/F; trainer caps per-speaker share automatically';
function spreadOrder(n) {
  if (n <= 0) return [];
  const order = [];
  const seen = new Set();
  const add = (i) => { if (i >= 0 && i < n && !seen.has(i)) { seen.add(i); order.push(i); } };
  add(0); add(n - 1);
  const queue = [[0, n - 1]];
  while (queue.length) {
    const [a, b] = queue.shift();
    const mid = Math.floor((a + b) / 2);
    add(mid);
    if (mid - a > 1) queue.push([a, mid]);
    if (b - mid > 1) queue.push([mid, b]);
  }
  for (let i = 0; i < n; i++) add(i);
  return order;
}
function suggestFromEpisodes(episodes, licenseStatus) {
  const pool = [];
  (episodes || []).forEach((ep, i) => {
    if (ep.downloaded) return;
    const probe = ep.probe || {};
    const verdict = probe.verdict || '';
    if (verdict !== 'PASS') return;
    const mins = Number(ep.minutes || probe.minutes || 0);
    if (mins && mins < 8) return;
    const gender = probe.gender || 'U';
    let score = 50;
    const reasons = ['studio PASS'];
    if (gender === 'F') { score += 20; reasons.push('female voice for balance'); }
    else if (gender === 'M') { score += 14; reasons.push('male studio voice'); }
    if (licenseStatus === 'ALLOW_CC_COMMERCIAL') { score += 10; reasons.push('CC-safe license'); }
    reasons.push('spread across episode list');
    pool.push({ index:i, score, minutes:mins, gender, verdict, reasons, title: ep.title || '' });
  });
  let picks = [];
  let total = 0;
  if (pool.length <= 3) {
    picks = pool.slice();
  } else {
    for (const idx of spreadOrder(pool.length)) {
      if (picks.length >= 6) break;
      if (picks.length >= 4 && total >= 240) break;
      const cand = pool[idx];
      const mins = cand.minutes || 0;
      if (picks.length && total + mins > 360) {
        if (picks.length >= 4 || total >= 240) break;
        continue;
      }
      picks.push(cand);
      total += mins;
      if (picks.length >= 6) break;
      if (picks.length >= 4 && total >= 300) break;
    }
    if (picks.length < 4) {
      const picked = new Set(picks.map(p => p.index));
      for (const cand of pool) {
        if (picked.has(cand.index)) continue;
        const mins = cand.minutes || 0;
        if (picks.length && total + mins > 360 && total >= 180) continue;
        picks.push(cand);
        picked.add(cand.index);
        total += mins;
        if (picks.length >= 4 || picks.length >= 6) break;
      }
    }
  }
  picks.sort((a, b) => a.index - b.index);
  total = picks.reduce((s, p) => s + (p.minutes || 0), 0);
  return {
    indexes: picks.map(p => p.index),
    picks,
    suggested_minutes: Math.round(total * 10) / 10,
    note: picks.length ? SUGGEST_NOTE : 'No studio PASS files yet. Auto-scan quality first; rejects stay unselected.',
  };
}

async function autoScanShow(cacheKey, parentKey, btn) {
  const data = EP_CACHE[cacheKey];
  if (!data) return;
  const urls = data.probe_targets && data.probe_targets.length
    ? data.probe_targets
    : data.episodes.filter(ep => ep.audio_url && !ep.probe).slice(0, 16).map(ep => ep.audio_url);
  if (!urls.length) {
    data.suggestion = suggestFromEpisodes(data.episodes, (DATA.items.find(x => x.key === parentKey)||{}).license_status);
    render();
    return;
  }
  if (btn) btn.disabled = true;
  toast(`Auto-scanning quality on ${urls.length} files...`);
  try {
    const r = await fetch('/api/probe/batch', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({urls, key:parentKey, limit:16}) });
    if (!r.ok) throw new Error(await r.text());
    const out = await r.json();
    const byUrl = {};
    (out.results || []).forEach(row => { if (row.probe) byUrl[row.url] = row.probe; });
    data.episodes.forEach(ep => {
      if (byUrl[ep.audio_url]) {
        ep.probe = byUrl[ep.audio_url];
        ep.duration_sec = ep.probe.duration_sec || ep.duration_sec;
        ep.minutes = ep.probe.minutes || ep.minutes;
      }
    });
    data.probe_targets = data.episodes.filter(ep => ep.audio_url && !ep.probe).slice(0, 16).map(ep => ep.audio_url);
    data.suggestion = suggestFromEpisodes(data.episodes, (DATA.items.find(x => x.key === parentKey)||{}).license_status);
    const passCount = data.episodes.filter(ep => ep.probe && ep.probe.verdict === 'PASS' && !ep.downloaded).length;
    if (passCount < 6 && data.probe_targets.length) {
      toast(`Need another quality pass. Suggested so far: ${data.suggestion.indexes.length} files.`);
      render();
      await autoScanShow(cacheKey, parentKey, btn);
      return;
    }
    toast(`Quality scan done. Suggested ${data.suggestion.indexes.length} files / ${data.suggestion.suggested_minutes} min.`);
    render();
  } catch (e) { toast('Auto-scan failed: ' + e.message); }
  finally { if (btn) btn.disabled = false; }
}

function selectSuggested(cacheKey) {
  const data = EP_CACHE[cacheKey];
  const sug = new Set((data && data.suggestion && data.suggestion.indexes) || []);
  document.querySelectorAll('.ep-check').forEach(el => {
    if (el.dataset.cache === cacheKey) el.checked = sug.has(Number(el.dataset.idx));
  });
}

async function downloadSuggested(cacheKey, parentKey, btn) {
  selectSuggested(cacheKey);
  await downloadBatch(selectedEpisodePayloads(cacheKey, parentKey), btn);
}

async function queueForKaggle(payloads, btn) {
  if (!payloads.length) { toast('No files selected.'); return; }
  if (btn) btn.disabled = true;
  try {
    const r = await fetch('/api/kaggle-queue/add', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({items: payloads}) });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    toast(`Queued +${d.added} file(s) for Kaggle 2x T4 (total ${d.count} / ${d.total_minutes} min)`);
    refreshKaggleBadge();
  } catch (e) { toast('Queue error: ' + e.message); }
  finally { if (btn) btn.disabled = false; }
}

async function queueSelectedForKaggle(cacheKey, parentKey, btn) {
  await queueForKaggle(selectedEpisodePayloads(cacheKey, parentKey), btn);
}

async function queueSuggestedForKaggle(cacheKey, parentKey, btn) {
  selectSuggested(cacheKey);
  await queueForKaggle(selectedEpisodePayloads(cacheKey, parentKey), btn);
}

async function openKaggleModal() {
  const r = await fetch('/api/kaggle-queue');
  const q = await r.json();
  document.getElementById('kaggleMeta').textContent = `${q.count} files queued (${q.total_minutes} min) · Saved at ${q.path} — paste into Cell 1 of kaggle/11_podcast_studio_ingest.ipynb`;
  document.getElementById('kaggleCode').value = 'KAGGLE_URLS = ' + JSON.stringify(q.items || [], null, 2);
  document.getElementById('kaggleModal').style.display = 'flex';
}

function copyKaggleCode() {
  navigator.clipboard.writeText(document.getElementById('kaggleCode').value);
  toast('Copied KAGGLE_URLS! Paste into Cell 1 of kaggle/11_podcast_studio_ingest.ipynb');
}

async function clearKaggleQueue() {
  await fetch('/api/kaggle-queue/clear', { method:'POST' });
  document.getElementById('kaggleCode').value = 'KAGGLE_URLS = []';
  document.getElementById('kaggleMeta').textContent = 'Queue cleared (0 files).';
  refreshKaggleBadge();
  toast('Cleared Kaggle queue');
}

function openEmail(show, email) {
  document.getElementById('emailMeta').textContent = `To: ${email}  |  Subject: درخواست مجوز استفاده از صدای پادکست ${show} برای آموزش هوش مصنوعی فارسی`;
  document.getElementById('emailBody').value =
`سلام و وقت بخیر،

امیدوارم حالتون عالی باشه. من مانی هستم و روی پروژه «نیمروز / پشمک» (توسعه هوش مصنوعی تبدیل متن به گفتار طبیعی فارسی با کیفیت استودیویی) کار می‌کنیم.

کیفیت صدا، بیان طبیعی و تولید حرفه‌ای پادکست «${show}» واقعاً فوق‌العاده است. می‌خواستم بپرسم آیا مایل هستید با یک مجوز غیرانحصاری و مکتوب اجازه بدید از فایل‌های صوتی پادکست شما صرفاً برای آموزش مدل هوش مصنوعی گفتار فارسی استفاده کنیم؟

- محتوای شما هیچ‌جا بازنشر نمی‌شود و صدای شما به صورت مستقیم کلون یا به نام شما منتشر نمی‌شود؛ صرفاً برای بهبود طبیعی‌بودن زبان فارسی مدل استفاده می‌شود.
- در صورت تمایل می‌توانیم هزینه مجوز توافقی پرداخت کنیم یا اعتبار رایگان API نیمروز + ذکر نام پادکست شما در بخش قدردانی پروژه را تقدیم کنیم.

خیلی ممنون می‌شم اگر نظرتون رو بفرمایید.
با احترام،
مانی — تیم نیمروز`;
  document.getElementById('emailModal').style.display = 'flex';
}

function copyEmail() {
  navigator.clipboard.writeText(document.getElementById('emailBody').value);
  toast('Copied Persian outreach template!');
}

loadItems();
</script>
</body>
</html>
"""


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    print(f"Pashmak Studio Scout running at http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
