"""Universal podcast studio catalog (`catalog.json`) + standalone HTML dashboard (`dashboard.html`).

Automatically updated on every `podcast_ingest pack` and `podcast_ingest upload` run so you
always have a single source of truth for total hours, speaker roster, M/F balance, length
buckets, Tier-1 progress (`docs/DATA_COLLECTION_SPEC.md`), and HF upload status.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

import numpy as np


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def update_catalog(
    batch_dir: Path,
    catalog_dir: Path | None = None,
    uploaded_repo: str | None = None,
    batch_name: str | None = None,
) -> dict[str, Any]:
    """Merge a packed batch directory into the universal `catalog.json` + `dashboard.html`."""
    batch_dir = Path(batch_dir).resolve()
    cat_dir = Path(catalog_dir).resolve() if catalog_dir else batch_dir.parent
    cat_dir.mkdir(parents=True, exist_ok=True)
    cat_path = cat_dir / "catalog.json"

    existing = _read_json(cat_path) or {"version": "podcast-catalog-v1", "batches": {}}
    batches: dict[str, dict[str, Any]] = existing.get("batches", {})

    bname = batch_name or batch_dir.name
    summ = _read_json(batch_dir / "summary.json") or {}
    speakers = _read_json(batch_dir / "speakers.json") or []
    manifest = _read_jsonl(batch_dir / "manifest.jsonl")

    # Per-recording breakdown from done.json + manifest
    rec_done = {}
    for dp in sorted((batch_dir / "recordings").glob("*/done.json")):
        d = _read_json(dp)
        if d and d.get("recording_id"):
            rec_done[d["recording_id"]] = d

    by_rec = defaultdict(list)
    for m in manifest:
        by_rec[m["recording_id"]].append(m)

    rec_entries = []
    for rid, items in sorted(by_rec.items()):
        rev = [x for x in items if x.get("status") == "review"]
        dn = rec_done.get(rid, {})
        first = items[0] if items else {}
        rec_entries.append({
            "recording_id": rid,
            "file": dn.get("file", ""),
            "show": first.get("show", ""),
            "license_tier": first.get("license_tier", "pending_review"),
            "source_sha256": first.get("source_sha256", ""),
            "duration_min": dn.get("duration_min", 0.0),
            "clean_region_min": dn.get("clean_region_min", 0.0),
            "clips": len(items),
            "review_clips": len(rev),
            "review_min": round(sum(float(x.get("duration_sec", 0.0)) for x in rev) / 60.0, 2),
        })

    # Sample clips for quick audition in dashboard (up to 12 spread across buckets)
    review_rows = [m for m in manifest if m.get("status") == "review"]
    samples = []
    for bucket in ("short", "core", "long"):
        b_rows = [m for m in review_rows if m.get("length_bucket") == bucket]
        for m in b_rows[:4]:
            try:
                rel_audio = (batch_dir / m["audio_path"]).resolve().relative_to(cat_dir).as_posix()
            except ValueError:
                rel_audio = (batch_dir / m["audio_path"]).resolve().as_posix()
            samples.append({
                "batch": bname,
                "id": m["id"],
                "speaker_id": m["speaker_id"],
                "gender": m.get("gender", "U"),
                "length_bucket": m.get("length_bucket", "core"),
                "duration_sec": round(float(m.get("duration_sec", 0.0)), 2),
                "text": m.get("text", ""),
                "hnr": m.get("hnr"),
                "snr_proxy_db": m.get("snr_proxy_db"),
                "f0_hz": m.get("f0_hz"),
                "audio_rel": rel_audio,
            })

    prev_batch = batches.get(bname, {})
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    batches[bname] = {
        "batch_name": bname,
        "path": str(batch_dir),
        "updated_at": now_iso,
        "uploaded_repo": uploaded_repo if uploaded_repo is not None else prev_batch.get("uploaded_repo", ""),
        "summary": summ,
        "speakers": speakers,
        "recordings": rec_entries,
        "samples": samples,
    }

    catalog = _aggregate_catalog(batches, now_iso)
    cat_path.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (cat_dir / "dashboard.html").write_text(render_dashboard_html(catalog), encoding="utf-8")
    return catalog


def _aggregate_catalog(batches: dict[str, dict[str, Any]], now_iso: str) -> dict[str, Any]:
    spk_acc: dict[str, dict[str, Any]] = {}
    all_recs: list[dict[str, Any]] = []
    tot_clips = 0
    tot_rev_clips = 0
    tot_rev_h = 0.0
    tot_hold_h = 0.0
    tot_consec = 0
    tot_buckets = Counter()
    tot_tags = Counter()
    tot_holds = Counter()

    for bname, b in sorted(batches.items()):
        s = b.get("summary") or {}
        tot_clips += int(s.get("clips", 0))
        tot_rev_clips += int(s.get("review_clips", 0))
        tot_rev_h += float(s.get("review_hours", 0.0))
        tot_hold_h += float(s.get("hold_hours", 0.0))
        tot_consec += int(s.get("consecutive_pairs", 0))
        for k, v in (s.get("content_tags") or {}).items():
            tot_tags[k] += int(v)
        for k, v in (s.get("hold_reasons") or {}).items():
            tot_holds[k] += int(v)

        for r in b.get("recordings") or []:
            all_recs.append({"batch": bname, **r})

        for sp in b.get("speakers") or []:
            sid = sp["speaker_id"]
            if sid not in spk_acc:
                spk_acc[sid] = {
                    "speaker_id": sid,
                    "gender": sp.get("gender", "U"),
                    "gender_source": sp.get("gender_source", "auto_f0"),
                    "f0s": [],
                    "hnrs": [],
                    "snrs": [],
                    "recordings": set(),
                    "batches": set(),
                    "review_clips": 0,
                    "review_min": 0.0,
                    "buckets": Counter(),
                    "consecutive_pairs": 0,
                }
            acc = spk_acc[sid]
            if sp.get("gender_source") == "manual" or acc["gender"] == "U":
                acc["gender"] = sp.get("gender", acc["gender"])
                acc["gender_source"] = sp.get("gender_source", acc["gender_source"])
            if sp.get("median_f0_hz") is not None:
                acc["f0s"].append(float(sp["median_f0_hz"]))
            if sp.get("mean_hnr") is not None:
                acc["hnrs"].append(float(sp["mean_hnr"]))
            if sp.get("mean_snr_db") is not None:
                acc["snrs"].append(float(sp["mean_snr_db"]))
            acc["recordings"].update(sp.get("recordings") or [])
            acc["batches"].add(bname)
            acc["review_clips"] += int(sp.get("review_clips", 0))
            acc["review_min"] += float(sp.get("review_min", 0.0))
            acc["consecutive_pairs"] += int(sp.get("consecutive_pairs", 0))
            for bk, cnt in (sp.get("buckets") or {}).items():
                acc["buckets"][bk] += int(cnt)
                tot_buckets[bk] += int(cnt)

    tot_rev_min = sum(a["review_min"] for a in spk_acc.values()) or 1e-9
    speakers_out = []
    for sid, a in sorted(spk_acc.items(), key=lambda kv: kv[1]["review_min"], reverse=True):
        speakers_out.append({
            "speaker_id": sid,
            "gender": a["gender"],
            "gender_source": a["gender_source"],
            "median_f0_hz": round(float(np.median(a["f0s"])), 1) if a["f0s"] else None,
            "sessions_count": len(a["recordings"]),
            "recordings": sorted(a["recordings"]),
            "batches": sorted(a["batches"]),
            "review_clips": a["review_clips"],
            "review_min": round(a["review_min"], 2),
            "share": round(a["review_min"] / tot_rev_min, 4),
            "buckets": {k: a["buckets"].get(k, 0) for k in ("short", "core", "long")},
            "consecutive_pairs": a["consecutive_pairs"],
            "mean_hnr": round(float(np.mean(a["hnrs"])), 3) if a["hnrs"] else 0.0,
            "mean_snr_db": round(float(np.mean(a["snrs"])), 1) if a["snrs"] else 0.0,
        })

    gender_balance = {}
    for g in ("M", "F", "U"):
        gs = [s for s in speakers_out if s["gender"] == g]
        if gs:
            gmin = sum(s["review_min"] for s in gs)
            gender_balance[g] = {
                "speakers": len(gs),
                "review_hours": round(gmin / 60.0, 3),
                "review_min": round(gmin, 2),
                "share": round(gmin / tot_rev_min, 4),
            }

    b_tot = sum(tot_buckets.values()) or 1
    totals = {
        "batches_count": len(batches),
        "recordings_count": len(all_recs),
        "speakers_count": len(speakers_out),
        "multi_session_speakers": sum(1 for s in speakers_out if s["sessions_count"] >= 2),
        "total_clips": tot_clips,
        "review_clips": tot_rev_clips,
        "review_hours": round(tot_rev_h, 3),
        "hold_hours": round(tot_hold_h, 3),
        "consecutive_pairs": tot_consec,
        "max_speaker_share": speakers_out[0]["share"] if speakers_out else 0.0,
        "gender_balance": gender_balance,
        "length_buckets": {k: round(tot_buckets.get(k, 0) / b_tot, 3) for k in ("short", "core", "long")},
        "content_tags": dict(tot_tags),
        "hold_reasons": dict(tot_holds),
        "tier1_target_hours": 25.0,
        "tier1_target_speakers": 15,
    }

    return {
        "version": "podcast-catalog-v1",
        "updated_at": now_iso,
        "totals": totals,
        "speakers": speakers_out,
        "recordings": all_recs,
        "batches": batches,
    }


def render_dashboard_html(catalog: dict[str, Any]) -> str:
    """Render a clean, self-contained dark HTML dashboard (zero external CDN deps)."""
    t = catalog["totals"]
    gb = t.get("gender_balance", {})
    lb = t.get("length_buckets", {})
    tags = t.get("content_tags", {})

    m_pct = round(100.0 * gb.get("M", {}).get("share", 0.0), 1)
    f_pct = round(100.0 * gb.get("F", {}).get("share", 0.0), 1)
    u_pct = round(100.0 * gb.get("U", {}).get("share", 0.0), 1)

    s_pct = round(100.0 * lb.get("short", 0.0), 1)
    c_pct = round(100.0 * lb.get("core", 0.0), 1)
    l_pct = round(100.0 * lb.get("long", 0.0), 1)

    tier1_h_pct = min(100.0, round(100.0 * t["review_hours"] / max(0.1, t["tier1_target_hours"]), 1))
    tier1_s_pct = min(100.0, round(100.0 * t["speakers_count"] / max(1, t["tier1_target_speakers"]), 1))
    max_spk_pct = round(100.0 * t["max_speaker_share"], 1)
    max_spk_cls = "warn" if max_spk_pct > 15.0 and t["speakers_count"] > 1 else "ok"

    spk_rows = []
    for s in catalog.get("speakers", []):
        g = s["gender"]
        g_badge = f'<span class="badge g-{g.lower()}">{html.escape(g)}</span>'
        bk = s.get("buckets", {})
        spk_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(s['speaker_id'])}</code></td>"
            f"<td>{g_badge}</td>"
            f"<td>{s.get('median_f0_hz') or '—'} Hz</td>"
            f"<td>{s['sessions_count']}</td>"
            f"<td><strong>{s['review_min']} min</strong></td>"
            f"<td>{round(s['share']*100,1)}%</td>"
            f"<td>{s['review_clips']}</td>"
            f"<td>{bk.get('short',0)} / {bk.get('core',0)} / {bk.get('long',0)}</td>"
            f"<td>{s['consecutive_pairs']}</td>"
            f"<td>{s['mean_hnr']}</td>"
            f"<td>{s['mean_snr_db']} dB</td>"
            f"</tr>"
        )

    batch_rows = []
    latest_samples = []
    for bname, b in sorted(catalog.get("batches", {}).items(), key=lambda kv: kv[1].get("updated_at", ""), reverse=True):
        bs = b.get("summary") or {}
        repo = b.get("uploaded_repo") or ""
        repo_cell = (
            f'<span class="badge ok">HF: {html.escape(repo)}</span>'
            if repo
            else '<span class="badge muted">Local only</span>'
        )
        batch_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(bname)}</strong></td>"
            f"<td>{len(b.get('recordings', []))}</td>"
            f"<td>{bs.get('review_clips', 0)} / {bs.get('clips', 0)}</td>"
            f"<td><strong>{bs.get('review_hours', 0.0)} h</strong></td>"
            f"<td>{bs.get('speakers_count', 0)}</td>"
            f"<td>{repo_cell}</td>"
            f"<td class=\"muted\">{html.escape(b.get('updated_at', ''))}</td>"
            f"</tr>"
        )
        if not latest_samples and b.get("samples"):
            latest_samples = b["samples"]

    sample_rows = []
    for sm in latest_samples:
        sample_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(sm['speaker_id'])}</code> <span class=\"badge g-{sm['gender'].lower()}\">{html.escape(sm['gender'])}</span></td>"
            f"<td><span class=\"badge\">{html.escape(sm['length_bucket'])}</span> {sm['duration_sec']}s</td>"
            f"<td dir=\"rtl\" class=\"fa\">{html.escape(sm['text'])}</td>"
            f"<td>HNR {sm.get('hnr') or '—'} · SNR {sm.get('snr_proxy_db') or '—'} dB</td>"
            f"<td><audio controls preload=\"none\" src=\"{html.escape(sm['audio_rel'])}\"></audio></td>"
            f"</tr>"
        )

    hold_pills = "".join(
        f'<span class="pill">{html.escape(k)}: <strong>{v}</strong></span>'
        for k, v in sorted((t.get("hold_reasons") or {}).items(), key=lambda kv: -kv[1])
    ) or '<span class="muted">None</span>'

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Pashmak Studio Podcast Data Catalog</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mu:#8b949e; --ac:#58a6ff; --gn:#3fb950; --am:#d29922; --pk:#f778ba; --pu:#a371f7; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--tx); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  .wrap {{ max-width:1240px; margin:0 auto; }}
  h1 {{ margin:0 0 4px; font-size:22px; }}
  h2 {{ margin:26px 0 10px; font-size:15px; color:var(--tx); letter-spacing:.2px; }}
  .sub {{ color:var(--mu); font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px 16px; }}
  .kpi {{ font-size:26px; font-weight:700; margin:4px 0; }}
  .lbl {{ font-size:12px; color:var(--mu); text-transform:uppercase; letter-spacing:.5px; }}
  .bar {{ height:10px; background:#21262d; border-radius:999px; overflow:hidden; display:flex; margin:8px 0 4px; }}
  .seg-m {{ background:var(--ac); }} .seg-f {{ background:var(--pk); }} .seg-u {{ background:#6e7681; }}
  .seg-s {{ background:var(--am); }} .seg-c {{ background:var(--gn); }} .seg-l {{ background:var(--pu); }}
  .seg-p {{ background:var(--gn); }}
  .legend {{ font-size:12px; color:var(--mu); display:flex; gap:12px; flex-wrap:wrap; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:10px; overflow:hidden; }}
  th,td {{ padding:9px 11px; border-bottom:1px solid var(--bd); text-align:left; font-size:13px; vertical-align:middle; }}
  th {{ background:#1c2128; color:var(--mu); font-weight:600; font-size:12px; }}
  tr:last-child td {{ border-bottom:none; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:#21262d; color:var(--tx); }}
  .g-m {{ background:#1f3a5f; color:#79c0ff; }} .g-f {{ background:#4a1d3a; color:#ff9bce; }} .g-u {{ background:#2b313a; color:var(--mu); }}
  .ok {{ background:#163822; color:#56d364; }} .warn {{ background:#3d2b0d; color:#e3b341; }} .muted {{ color:var(--mu); }}
  .pill {{ display:inline-block; margin:2px 6px 2px 0; padding:3px 9px; border-radius:999px; background:#21262d; font-size:12px; }}
  .fa {{ font-family:"Vazirmatn","Tahoma",sans-serif; font-size:14px; line-height:1.7; max-width:460px; }}
  audio {{ height:30px; width:210px; }}
  code {{ font-size:12px; color:#a5d6ff; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Pashmak Studio Podcast Data Catalog</h1>
  <div class="sub">Auto-updated on every <code>podcast_ingest pack</code> &amp; <code>upload</code> · Last updated: <strong>{html.escape(catalog['updated_at'])}</strong> · Spec: <code>docs/DATA_COLLECTION_SPEC.md</code></div>

  <div class="grid">
    <div class="card">
      <div class="lbl">Clean Review Hours</div>
      <div class="kpi">{t['review_hours']} h</div>
      <div class="bar"><div class="seg-p" style="width:{tier1_h_pct}%"></div></div>
      <div class="legend"><span>Tier-1 target: {t['tier1_target_hours']} h ({tier1_h_pct}%)</span> · <span>Held: {t['hold_hours']} h</span></div>
    </div>
    <div class="card">
      <div class="lbl">Speakers (Multi-Session)</div>
      <div class="kpi">{t['speakers_count']} <span class="muted" style="font-size:15px">({t['multi_session_speakers']} multi)</span></div>
      <div class="bar"><div class="seg-p" style="width:{tier1_s_pct}%"></div></div>
      <div class="legend"><span>Tier-1 target: {t['tier1_target_speakers']} spk</span> · <span class="badge {max_spk_cls}">Max share: {max_spk_pct}%</span></div>
    </div>
    <div class="card">
      <div class="lbl">Clips &amp; Continuations</div>
      <div class="kpi">{t['review_clips']:,}</div>
      <div class="legend"><span>Total sliced: {t['total_clips']:,}</span> · <span>Consecutive pairs: <strong>{t['consecutive_pairs']:,}</strong></span></div>
    </div>
    <div class="card">
      <div class="lbl">Content Diversity (Spec §2)</div>
      <div style="margin-top:6px">
        <span class="pill">Numbers/Prices: <strong>{tags.get('has_numbers',0)}</strong></span>
        <span class="pill">Questions: <strong>{tags.get('has_question',0)}</strong></span>
        <span class="pill">FA–EN Code-Switch: <strong>{tags.get('has_latin',0)}</strong></span>
      </div>
    </div>
  </div>

  <div class="grid" style="margin-top:12px">
    <div class="card">
      <div class="lbl">Gender Balance (Spec §3 Target: 50% M / 50% F)</div>
      <div class="bar">
        <div class="seg-m" style="width:{m_pct}%"></div>
        <div class="seg-f" style="width:{f_pct}%"></div>
        <div class="seg-u" style="width:{u_pct}%"></div>
      </div>
      <div class="legend">
        <span>Male: <strong>{m_pct}%</strong> ({gb.get('M',{}).get('speakers',0)} spk, {gb.get('M',{}).get('review_min',0)}m)</span>
        <span>Female: <strong>{f_pct}%</strong> ({gb.get('F',{}).get('speakers',0)} spk, {gb.get('F',{}).get('review_min',0)}m)</span>
      </div>
    </div>
    <div class="card">
      <div class="lbl">Length Buckets (Spec §1A Target: 15% Short / 65% Core / 20% Long)</div>
      <div class="bar">
        <div class="seg-s" style="width:{s_pct}%"></div>
        <div class="seg-c" style="width:{c_pct}%"></div>
        <div class="seg-l" style="width:{l_pct}%"></div>
      </div>
      <div class="legend">
        <span>Short (1.2–3s): <strong>{s_pct}%</strong></span>
        <span>Core (3–11s): <strong>{c_pct}%</strong></span>
        <span>Long (11–18s): <strong>{l_pct}%</strong></span>
      </div>
    </div>
  </div>

  <h2>Speaker Roster</h2>
  <table>
    <thead><tr><th>Speaker ID</th><th>Gender</th><th>Median F0</th><th>Sessions</th><th>Review Min</th><th>Share</th><th>Clips</th><th>Short / Core / Long</th><th>Cont. Pairs</th><th>HNR</th><th>SNR</th></tr></thead>
    <tbody>{"".join(spk_rows) or '<tr><td colspan="11" class="muted">No speakers yet</td></tr>'}</tbody>
  </table>

  <h2>Processed Batches</h2>
  <table>
    <thead><tr><th>Batch</th><th>Recordings</th><th>Review / Total Clips</th><th>Review Hours</th><th>Speakers</th><th>HF Upload</th><th>Updated</th></tr></thead>
    <tbody>{"".join(batch_rows) or '<tr><td colspan="7" class="muted">No batches yet</td></tr>'}</tbody>
  </table>

  <h2>Hold Reasons (QA Filter Audit)</h2>
  <div class="card">{hold_pills}</div>

  <h2>Latest Batch Audio Spot-Check</h2>
  <table>
    <thead><tr><th>Speaker</th><th>Bucket / Dur</th><th>Transcript (Nava Offline)</th><th>Acoustics</th><th>Listen</th></tr></thead>
    <tbody>{"".join(sample_rows) or '<tr><td colspan="5" class="muted">No samples</td></tr>'}</tbody>
  </table>
</div>
</body>
</html>
"""
