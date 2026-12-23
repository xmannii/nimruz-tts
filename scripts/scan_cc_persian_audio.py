"""Discover commercially clean (CC0 / CC-BY / Public Domain) Persian studio audio leads.

Scans:
  1. Internet Archive (archive.org) free AdvancedSearch JSON API for Persian audio
     with explicit CC-BY / CC0 / Public Domain licenses (strictly excluding NC / SA / ND).
  2. Existing Persian RSS feeds (`docs/data-discovery/2026-12-21/podcast_feeds.csv` and/or
     any `--opml` file) for `<podcast:license>`, `<cc:license>`, `<copyright>`, CC mentions
     in descriptions, and creator `<itunes:email>` / website outreach contacts.

Metadata-only (downloads ZERO audio). Outputs clean CSVs under `outputs/cc_scan/`.

Usage:
    .venv/bin/python scripts/scan_cc_persian_audio.py
    .venv/bin/python scripts/scan_cc_persian_audio.py --opml path/to/persian_podcasts.opml
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

UA = "NimruzPashmakDataScanner/1.0 (+https://github.com/xmannii/nimruz-tts)"
ARCHIVE_SEARCH_URL = "https://archive.org/advancedsearch.php"
ARCHIVE_META_URL = "https://archive.org/metadata/{identifier}"

# Strict commercial-safe license URL matching (closed-source API safe)
SAFE_CC_RE = re.compile(
    r"(creativecommons\.org/licenses/by/\d|creativecommons\.org/publicdomain/(zero|mark)|publicdomain)",
    re.I,
)
FORBIDDEN_LICENSE_RE = re.compile(
    r"(by-nc|by-sa|by-nd|nc-sa|nc-nd|noncommercial|non-commercial|sharealike|all rights reserved|غیرتجاری|تمام حقوق محفوظ)",
    re.I,
)
CC_MENTION_RE = re.compile(
    r"(creative\s*commons|cc[-\s]?by|cc0|public\s*domain|کریتیو\s*کامنز|مالکیت\s*عمومی|بازنشر\s*آزاد)",
    re.I,
)
# Skip obvious non-speech / musical / religious chanting items on Archive.org
SKIP_TITLE_RE = re.compile(
    r"(music|song|album|tar|setar|santur|ney|kamancheh|dastgah|radif|concert|mp3\s*songs|"
    r"quran|qoran|قرآن|تلاوت|موسیقی|آهنگ|ترانه|کنسرت|تصنیف|ردیف|مداحی|نوحه|اذان|دعا|زیارت|شعرخوانی|شاهنامه)",
    re.I,
)
AUDIO_EXTS = (".flac", ".wav", ".mp3", ".m4a", ".ogg", ".opus")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def _http_get(url: str, timeout: float = 15.0, max_bytes: int = 2_500_000) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(max_bytes)


def classify_license_text(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return "UNKNOWN"
    if FORBIDDEN_LICENSE_RE.search(t):
        if re.search(r"by-sa|sharealike", t, re.I) and not re.search(r"nc|noncommercial", t, re.I):
            return "REJECT_SA"
        if re.search(r"nc|noncommercial|غیرتجاری", t, re.I):
            return "REJECT_NC"
        return "ALL_RIGHTS_RESERVED"
    if SAFE_CC_RE.search(t):
        return "ALLOW_CC_COMMERCIAL"
    if CC_MENTION_RE.search(t):
        return "CHECK_CC_MENTION"
    return "UNKNOWN"


def scan_archive_org(rows_limit: int = 300, meta_workers: int = 8) -> list[dict[str, Any]]:
    # Note: Archive.org Solr tokenizes URLs on '/', so match broad licenseurl wildcards
    # and apply strict commercial-safe CC-BY / CC0 / Public Domain filtering in Python.
    query = (
        'mediatype:audio AND (language:Persian OR language:Farsi OR language:fas OR language:per '
        'OR title:پادکست OR title:"کتاب صوتی" OR title:"داستان صوتی") '
        'AND (licenseurl:*creativecommons* OR licenseurl:*publicdomain*)'
    )
    params = {
        "q": query,
        "fl[]": ["identifier", "title", "creator", "language", "licenseurl", "date", "downloads", "subject", "description"],
        "sort[]": "downloads desc",
        "rows": str(rows_limit),
        "page": "1",
        "output": "json",
    }
    url = ARCHIVE_SEARCH_URL + "?" + urllib.parse.urlencode(params, doseq=True)
    raw = json.loads(_http_get(url, timeout=25.0).decode("utf-8", errors="replace"))
    docs = (raw.get("response") or {}).get("docs") or []

    # Pre-filter by strict commercial-safe license & non-music/non-chanting title
    candidates = []
    for d in docs:
        lic = str(d.get("licenseurl") or "")
        if classify_license_text(lic) != "ALLOW_CC_COMMERCIAL":
            continue
        title = str(d.get("title") or "")
        subj = " ".join(d.get("subject") if isinstance(d.get("subject"), list) else [str(d.get("subject") or "")])
        if SKIP_TITLE_RE.search(f"{title} {subj}"):
            continue
        candidates.append(d)

    def _enrich(doc: dict[str, Any]) -> dict[str, Any] | None:
        ident = str(doc.get("identifier") or "")
        if not ident:
            return None
        audio_files = 0
        total_sec = 0.0
        formats: set[str] = set()
        sample_url = ""
        try:
            meta = json.loads(_http_get(ARCHIVE_META_URL.format(identifier=urllib.parse.quote(ident)), timeout=15.0).decode("utf-8", errors="replace"))
            for f in meta.get("files") or []:
                name = str(f.get("name") or "")
                low = name.lower()
                # Prefer original audio files (skip Archive.org derivative 64kbps mp3 if original exists)
                if f.get("source") == "original" and low.endswith(AUDIO_EXTS):
                    audio_files += 1
                    formats.add(Path(low).suffix.lstrip("."))
                    if not sample_url:
                        sample_url = f"https://archive.org/download/{ident}/{urllib.parse.quote(name)}"
                    ln = f.get("length")
                    if ln:
                        total_sec += _parse_runtime(str(ln))
        except Exception:
            pass
        return {
            "identifier": ident,
            "title": str(doc.get("title") or "").replace("\n", " ").strip(),
            "creator": str(doc.get("creator") or "").replace("\n", " ").strip(),
            "language": str(doc.get("language") or ""),
            "licenseurl": str(doc.get("licenseurl") or ""),
            "audio_files": audio_files,
            "est_hours": round(total_sec / 3600.0, 2),
            "formats": ",".join(sorted(formats)),
            "downloads": int(doc.get("downloads") or 0),
            "page_url": f"https://archive.org/details/{ident}",
            "sample_audio_url": sample_url,
        }

    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=meta_workers) as pool:
        futs = [pool.submit(_enrich, c) for c in candidates]
        for fut in as_completed(futs):
            res = fut.result()
            if res and res["audio_files"] > 0:
                out.append(res)
    out.sort(key=lambda r: (r["est_hours"], r["downloads"]), reverse=True)
    return out


def _parse_runtime(val: str) -> float:
    s = val.strip()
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


def _load_rss_list(csv_path: Path | None, opml_path: Path | None) -> list[dict[str, str]]:
    feeds: dict[str, dict[str, str]] = {}
    if csv_path and csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                url = (row.get("url") or "").strip()
                if url:
                    feeds[url] = {
                        "feed": (row.get("feed") or "").strip(),
                        "url": url,
                        "hours": (row.get("hours") or "").strip(),
                        "episodes": (row.get("episodes") or "").strip(),
                    }
    if opml_path and opml_path.is_file():
        root = ET.parse(opml_path).getroot()
        for el in root.iter("outline"):
            url = (el.attrib.get("xmlUrl") or el.attrib.get("url") or "").strip()
            if url and url not in feeds:
                feeds[url] = {
                    "feed": (el.attrib.get("title") or el.attrib.get("text") or url).strip(),
                    "url": url,
                    "hours": "",
                    "episodes": "",
                }
    return list(feeds.values())


def _inspect_rss_feed(item: dict[str, str]) -> dict[str, Any]:
    url = item["url"]
    res = {
        "feed": item["feed"],
        "url": url,
        "hours": item["hours"],
        "episodes": item["episodes"],
        "license_status": "FETCH_ERROR",
        "license_tag": "",
        "copyright": "",
        "email": "",
        "website": "",
        "author": "",
        "cc_snippet": "",
    }
    try:
        raw = _http_get(url, timeout=12.0, max_bytes=400_000)
        # Parse just header + first items cleanly even if truncated
        text = raw.decode("utf-8", errors="replace")
        # Extract channel header before first <item> for fast, truncation-safe parsing
        head = text.split("<item", 1)[0]
        def _tag(pat: str) -> str:
            m = re.search(pat, head, re.I | re.S)
            if not m:
                return ""
            val = re.sub(r"<!\[CDATA\[(.*?)\]\]>", r"\1", m.group(1), flags=re.S)
            val = re.sub(r"<[^>]+>", " ", val)
            return re.sub(r"\s+", " ", val).strip()[:300]

        lic_tag = _tag(r"<(?:podcast|cc|creativeCommons):license[^>]*>(.*?)</(?:podcast|cc|creativeCommons):license>")
        cpr = _tag(r"<copyright[^>]*>(.*?)</copyright>")
        desc = _tag(r"<description[^>]*>(.*?)</description>")
        author = _tag(r"<itunes:author[^>]*>(.*?)</itunes:author>")
        email = _tag(r"<itunes:email[^>]*>(.*?)</itunes:email>") or _tag(r"<managingEditor[^>]*>(.*?)</managingEditor>")
        if not email:
            em = EMAIL_RE.search(head)
            if em and "noreply" not in em.group(0).lower() and "anchor.fm" not in em.group(0).lower():
                email = em.group(0)
        website = _tag(r"<link[^>]*>(.*?)</link>")

        combined = " | ".join(x for x in (lic_tag, cpr, desc) if x)
        status = classify_license_text(lic_tag or cpr or desc)
        cc_match = CC_MENTION_RE.search(combined)
        snippet = ""
        if cc_match:
            i0 = max(0, cc_match.start() - 40)
            i1 = min(len(combined), cc_match.end() + 80)
            snippet = combined[i0:i1]

        res.update({
            "license_status": status,
            "license_tag": lic_tag,
            "copyright": cpr,
            "email": email,
            "website": website,
            "author": author,
            "cc_snippet": snippet,
        })
    except Exception as e:
        res["cc_snippet"] = f"{type(e).__name__}: {str(e)[:80]}"
    return res


def scan_rss_feeds(feeds: list[dict[str, str]], workers: int = 12) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_inspect_rss_feed, f) for f in feeds]
        for fut in as_completed(futs):
            out.append(fut.result())
    rank = {"ALLOW_CC_COMMERCIAL": 0, "CHECK_CC_MENTION": 1, "UNKNOWN": 2, "REJECT_SA": 3, "REJECT_NC": 4, "ALL_RIGHTS_RESERVED": 5, "FETCH_ERROR": 6}
    out.sort(key=lambda r: (rank.get(r["license_status"], 9), -(float(r["hours"]) if r["hours"] else 0.0)))
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rss-csv", default="docs/data-discovery/2026-12-21/podcast_feeds.csv")
    ap.add_argument("--opml", default="")
    ap.add_argument("--archive-rows", type=int, default=120)
    ap.add_argument("--out-dir", default="outputs/cc_scan")
    ap.add_argument("--skip-archive", action="store_true")
    ap.add_argument("--skip-rss", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_archive:
        print(f"[archive.org] querying up to {args.archive_rows} CC-BY/CC0/PD Persian audio items...", flush=True)
        arch = scan_archive_org(rows_limit=args.archive_rows)
        arch_fields = ["identifier", "title", "creator", "language", "licenseurl", "audio_files", "est_hours", "formats", "downloads", "page_url", "sample_audio_url"]
        _write_csv(out_dir / "archive_org_cc_persian.csv", arch, arch_fields)
        tot_h = sum(r["est_hours"] for r in arch)
        print(f"[archive.org] kept {len(arch)} commercial-safe speech candidates (~{tot_h:.1f} est. hours) -> {out_dir / 'archive_org_cc_persian.csv'}")
        for r in arch[:10]:
            print(f"  - {r['est_hours']:5.1f}h | {r['audio_files']:3d} files | {r['formats']:8s} | {r['title'][:60]} | {r['page_url']}")

    if not args.skip_rss:
        feeds = _load_rss_list(Path(args.rss_csv) if args.rss_csv else None, Path(args.opml) if args.opml else None)
        print(f"[rss] inspecting {len(feeds)} Persian podcast feeds for CC tags & creator emails...", flush=True)
        rss = scan_rss_feeds(feeds)
        rss_fields = ["license_status", "feed", "hours", "episodes", "author", "email", "website", "license_tag", "copyright", "cc_snippet", "url"]
        _write_csv(out_dir / "rss_license_and_contacts.csv", rss, rss_fields)
        by_st: dict[str, int] = {}
        with_email = 0
        for r in rss:
            by_st[r["license_status"]] = by_st.get(r["license_status"], 0) + 1
            if r["email"]:
                with_email += 1
        print(f"[rss] status counts: {by_st} | feeds with creator email: {with_email}/{len(rss)} -> {out_dir / 'rss_license_and_contacts.csv'}")
        for r in rss:
            if r["license_status"] in ("ALLOW_CC_COMMERCIAL", "CHECK_CC_MENTION"):
                print(f"  [CC!] {r['license_status']} | {r['hours']}h | {r['feed']} | {r['license_tag'] or r['copyright'] or r['cc_snippet']}")


if __name__ == "__main__":
    main()
