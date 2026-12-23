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

    clips = [_clip_payload(batch_dir, cat_dir, bname, m) for m in manifest]
    # Keep a tiny sample list for older catalog consumers; dashboard uses full `clips`.
    review_rows = [c for c in clips if c.get("status") == "review"]
    samples = []
    for bucket in ("short", "core", "long"):
        samples.extend([c for c in review_rows if c.get("length_bucket") == bucket][:4])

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
        "clips": clips,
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

    all_clips: list[dict[str, Any]] = []
    for bname, b in sorted(batches.items()):
        batch_clips = b.get("clips") or b.get("samples") or []
        all_clips.extend(batch_clips)

    return {
        "version": "podcast-catalog-v1",
        "updated_at": now_iso,
        "totals": totals,
        "speakers": speakers_out,
        "recordings": all_recs,
        "clips": all_clips,
        "batches": batches,
    }


def _clip_payload(batch_dir: Path, cat_dir: Path, bname: str, m: dict[str, Any]) -> dict[str, Any]:
    audio_path = m.get("audio_path") or ""
    try:
        rel_audio = (batch_dir / audio_path).resolve().relative_to(cat_dir).as_posix()
    except ValueError:
        rel_audio = (batch_dir / audio_path).resolve().as_posix() if audio_path else ""
    return {
        "batch": bname,
        "id": m.get("id", ""),
        "speaker_id": m.get("speaker_id", ""),
        "gender": m.get("gender", "U"),
        "status": m.get("status", "review"),
        "reason": m.get("reason", ""),
        "recording_id": m.get("recording_id", ""),
        "show": m.get("show", ""),
        "length_bucket": m.get("length_bucket", "core"),
        "duration_sec": round(float(m.get("duration_sec", 0.0)), 2),
        "start_sec": m.get("start_sec"),
        "text": m.get("text", ""),
        "hnr": m.get("hnr"),
        "snr_proxy_db": m.get("snr_proxy_db"),
        "f0_hz": m.get("f0_hz"),
        "cps": m.get("cps"),
        "audio_rel": rel_audio,
    }


def _json_for_html(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def render_dashboard_html(catalog: dict[str, Any]) -> str:
    """Render a self-contained dark HTML dashboard with clip filters and a sticky player."""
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
        bk = s.get("buckets", {})
        sid = html.escape(s["speaker_id"])
        spk_rows.append(
            f'<tr class="spk-row" data-speaker="{sid}" data-gender="{html.escape(g)}">'
            f"<td><code>{sid}</code></td>"
            f'<td><span class="badge g-{html.escape(g.lower())}">{html.escape(g)}</span></td>'
            f"<td>{s.get('median_f0_hz') or '—'} Hz</td>"
            f"<td>{s['sessions_count']}</td>"
            f"<td><strong>{s['review_min']} min</strong></td>"
            f"<td>{round(s['share'] * 100, 1)}%</td>"
            f"<td>{s['review_clips']}</td>"
            f"<td>{bk.get('short', 0)} / {bk.get('core', 0)} / {bk.get('long', 0)}</td>"
            f"<td>{s['consecutive_pairs']}</td>"
            f"<td>{s['mean_hnr']}</td>"
            f"<td>{s['mean_snr_db']} dB</td>"
            f"</tr>"
        )

    batch_rows = []
    for bname, b in sorted(catalog.get("batches", {}).items(), key=lambda kv: kv[1].get("updated_at", ""), reverse=True):
        bs = b.get("summary") or {}
        repo = b.get("uploaded_repo") or ""
        repo_cell = (
            f'<span class="badge ok">HF: {html.escape(repo)}</span>'
            if repo
            else '<span class="badge muted">Local only</span>'
        )
        batch_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(bname)}</strong></td>"
            f"<td>{len(b.get('recordings', []))}</td>"
            f"<td>{bs.get('review_clips', 0)} / {bs.get('clips', 0)}</td>"
            f"<td><strong>{bs.get('review_hours', 0.0)} h</strong></td>"
            f"<td>{bs.get('speakers_count', 0)}</td>"
            f"<td>{repo_cell}</td>"
            f"<td class=\"muted\">{html.escape(b.get('updated_at', ''))}</td>"
            "</tr>"
        )

    rec_opts = ['<option value="">All recordings</option>']
    for r in catalog.get("recordings") or []:
        rid = html.escape(str(r.get("recording_id") or ""))
        label = html.escape(str(r.get("file") or r.get("recording_id") or ""))
        rec_opts.append(f'<option value="{rid}">{label}</option>')

    hold_pills = "".join(
        f'<span class="pill">{html.escape(k)}: <strong>{v}</strong></span>'
        for k, v in sorted((t.get("hold_reasons") or {}).items(), key=lambda kv: -kv[1])
    ) or '<span class="muted">None</span>'

    replacements = {
        "__UPDATED__": html.escape(str(catalog.get("updated_at") or "")),
        "__REVIEW_HOURS__": html.escape(str(t["review_hours"])),
        "__TIER1_H_PCT__": str(tier1_h_pct),
        "__TIER1_HOURS__": html.escape(str(t["tier1_target_hours"])),
        "__HOLD_HOURS__": html.escape(str(t["hold_hours"])),
        "__SPEAKERS_COUNT__": html.escape(str(t["speakers_count"])),
        "__MULTI_SPEAKERS__": html.escape(str(t["multi_session_speakers"])),
        "__TIER1_S_PCT__": str(tier1_s_pct),
        "__TIER1_SPEAKERS__": html.escape(str(t["tier1_target_speakers"])),
        "__MAX_SPK_CLS__": max_spk_cls,
        "__MAX_SPK_PCT__": str(max_spk_pct),
        "__REVIEW_CLIPS__": f"{t['review_clips']:,}",
        "__TOTAL_CLIPS__": f"{t['total_clips']:,}",
        "__CONSEC__": f"{t['consecutive_pairs']:,}",
        "__TAG_NUM__": html.escape(str(tags.get("has_numbers", 0))),
        "__TAG_Q__": html.escape(str(tags.get("has_question", 0))),
        "__TAG_LATIN__": html.escape(str(tags.get("has_latin", 0))),
        "__M_PCT__": str(m_pct),
        "__F_PCT__": str(f_pct),
        "__U_PCT__": str(u_pct),
        "__M_SPK__": html.escape(str(gb.get("M", {}).get("speakers", 0))),
        "__F_SPK__": html.escape(str(gb.get("F", {}).get("speakers", 0))),
        "__M_MIN__": html.escape(str(gb.get("M", {}).get("review_min", 0))),
        "__F_MIN__": html.escape(str(gb.get("F", {}).get("review_min", 0))),
        "__S_PCT__": str(s_pct),
        "__C_PCT__": str(c_pct),
        "__L_PCT__": str(l_pct),
        "__SPK_ROWS__": "".join(spk_rows) or '<tr><td colspan="11" class="muted">No speakers yet</td></tr>',
        "__BATCH_ROWS__": "".join(batch_rows) or '<tr><td colspan="7" class="muted">No batches yet</td></tr>',
        "__HOLD_PILLS__": hold_pills,
        "__REC_OPTS__": "".join(rec_opts),
        "__CLIPS_JSON__": _json_for_html(catalog.get("clips") or []),
        "__SPEAKERS_JSON__": _json_for_html(catalog.get("speakers") or []),
    }
    out = _DASHBOARD_HTML
    for key, val in replacements.items():
        out = out.replace(key, val)
    return out


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Pashmak Studio Podcast Data Catalog</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --bd:#30363d; --tx:#e6edf3; --mu:#8b949e; --ac:#58a6ff; --gn:#3fb950; --am:#d29922; --pk:#f778ba; --pu:#a371f7; }
  * { box-sizing:border-box; }
  body { margin:0; padding:24px 24px 120px; background:var(--bg); color:var(--tx); font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .wrap { max-width:1280px; margin:0 auto; }
  h1 { margin:0 0 4px; font-size:22px; }
  h2 { margin:26px 0 10px; font-size:15px; }
  .sub { color:var(--mu); font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px 16px; }
  .kpi { font-size:26px; font-weight:700; margin:4px 0; }
  .lbl { font-size:12px; color:var(--mu); text-transform:uppercase; letter-spacing:.5px; }
  .bar { height:10px; background:#21262d; border-radius:999px; overflow:hidden; display:flex; margin:8px 0 4px; }
  .seg-m { background:var(--ac); } .seg-f { background:var(--pk); } .seg-u { background:#6e7681; }
  .seg-s { background:var(--am); } .seg-c { background:var(--gn); } .seg-l { background:var(--pu); }
  .seg-p { background:var(--gn); }
  .legend { font-size:12px; color:var(--mu); display:flex; gap:12px; flex-wrap:wrap; }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:10px; overflow:hidden; }
  th,td { padding:9px 11px; border-bottom:1px solid var(--bd); text-align:left; font-size:13px; vertical-align:middle; }
  th { background:#1c2128; color:var(--mu); font-weight:600; font-size:12px; }
  tr:last-child td { border-bottom:none; }
  .spk-row { cursor:pointer; }
  .spk-row:hover, .spk-row.active { background:#1c2736; }
  .badge { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; background:#21262d; color:var(--tx); }
  .g-m { background:#1f3a5f; color:#79c0ff; } .g-f { background:#4a1d3a; color:#ff9bce; } .g-u { background:#2b313a; color:var(--mu); }
  .st-review { background:#163822; color:#56d364; } .st-hold { background:#3d2b0d; color:#e3b341; }
  .ok { background:#163822; color:#56d364; } .warn { background:#3d2b0d; color:#e3b341; } .muted { color:var(--mu); }
  .pill { display:inline-block; margin:2px 6px 2px 0; padding:3px 9px; border-radius:999px; background:#21262d; font-size:12px; }
  .fa { font-family:"Vazirmatn","Tahoma",sans-serif; font-size:15px; line-height:1.8; }
  code { font-size:12px; color:#a5d6ff; }
  .filters { position:sticky; top:0; z-index:5; background:rgba(13,17,23,.96); border:1px solid var(--bd); border-radius:12px; padding:12px; margin:18px 0 12px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:8px; }
  .row:last-child { margin-bottom:0; }
  button, select, input[type=search] { background:#21262d; color:var(--tx); border:1px solid var(--bd); border-radius:8px; padding:7px 10px; font:inherit; }
  button { cursor:pointer; }
  button.active, .chip.active { background:#1f3a5f; border-color:#388bfd; color:#79c0ff; }
  .chip { border-radius:999px; padding:5px 10px; }
  input[type=search] { min-width:240px; flex:1; }
  .count { color:var(--mu); font-size:13px; }
  .clips { display:flex; flex-direction:column; gap:8px; }
  .clip { display:grid; grid-template-columns:52px 1fr; gap:12px; background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:10px 12px; }
  .clip.active { border-color:#388bfd; box-shadow:0 0 0 1px #388bfd inset; }
  .play { width:52px; height:52px; border-radius:50%; font-size:18px; }
  .meta { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:4px; }
  .stats { color:var(--mu); font-size:12px; }
  .playerbar { position:fixed; left:0; right:0; bottom:0; background:#0d1117ee; border-top:1px solid var(--bd); padding:10px 16px; }
  .playerinner { max-width:1280px; margin:0 auto; display:grid; grid-template-columns:auto 1fr; gap:12px; align-items:center; }
  .playerbar audio { width:100%; height:36px; }
  .now { font-size:13px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Pashmak Studio Podcast Data Catalog</h1>
  <div class="sub">Filter by speaker, gender, status, recording, and text. Click a clip or speaker to listen. Last updated: <strong>__UPDATED__</strong></div>

  <div class="grid">
    <div class="card">
      <div class="lbl">Clean Review Hours</div>
      <div class="kpi">__REVIEW_HOURS__ h</div>
      <div class="bar"><div class="seg-p" style="width:__TIER1_H_PCT__%"></div></div>
      <div class="legend"><span>Tier-1 target: __TIER1_HOURS__ h (__TIER1_H_PCT__%)</span> · <span>Held: __HOLD_HOURS__ h</span></div>
    </div>
    <div class="card">
      <div class="lbl">Speakers (Multi-Session)</div>
      <div class="kpi">__SPEAKERS_COUNT__ <span class="muted" style="font-size:15px">(__MULTI_SPEAKERS__ multi)</span></div>
      <div class="bar"><div class="seg-p" style="width:__TIER1_S_PCT__%"></div></div>
      <div class="legend"><span>Tier-1 target: __TIER1_SPEAKERS__ spk</span> · <span class="badge __MAX_SPK_CLS__">Max share: __MAX_SPK_PCT__%</span></div>
    </div>
    <div class="card">
      <div class="lbl">Clips &amp; Continuations</div>
      <div class="kpi">__REVIEW_CLIPS__</div>
      <div class="legend"><span>Total sliced: __TOTAL_CLIPS__</span> · <span>Consecutive pairs: <strong>__CONSEC__</strong></span></div>
    </div>
    <div class="card">
      <div class="lbl">Content Diversity</div>
      <div style="margin-top:6px">
        <span class="pill">Numbers/Prices: <strong>__TAG_NUM__</strong></span>
        <span class="pill">Questions: <strong>__TAG_Q__</strong></span>
        <span class="pill">FA–EN Code-Switch: <strong>__TAG_LATIN__</strong></span>
      </div>
    </div>
  </div>

  <div class="grid" style="margin-top:12px">
    <div class="card">
      <div class="lbl">Gender Balance (target 50% M / 50% F)</div>
      <div class="bar">
        <div class="seg-m" style="width:__M_PCT__%"></div>
        <div class="seg-f" style="width:__F_PCT__%"></div>
        <div class="seg-u" style="width:__U_PCT__%"></div>
      </div>
      <div class="legend">
        <span>Male: <strong>__M_PCT__%</strong> (__M_SPK__ spk, __M_MIN__m)</span>
        <span>Female: <strong>__F_PCT__%</strong> (__F_SPK__ spk, __F_MIN__m)</span>
      </div>
    </div>
    <div class="card">
      <div class="lbl">Length Buckets (target 15 / 65 / 20)</div>
      <div class="bar">
        <div class="seg-s" style="width:__S_PCT__%"></div>
        <div class="seg-c" style="width:__C_PCT__%"></div>
        <div class="seg-l" style="width:__L_PCT__%"></div>
      </div>
      <div class="legend">
        <span>Short: <strong>__S_PCT__%</strong></span>
        <span>Core: <strong>__C_PCT__%</strong></span>
        <span>Long: <strong>__L_PCT__%</strong></span>
      </div>
    </div>
  </div>

  <h2>Speaker Roster</h2>
  <div class="sub">Click a speaker row to filter the clip browser.</div>
  <table>
    <thead><tr><th>Speaker ID</th><th>Gender</th><th>Median F0</th><th>Sessions</th><th>Review Min</th><th>Share</th><th>Clips</th><th>Short / Core / Long</th><th>Cont. Pairs</th><th>HNR</th><th>SNR</th></tr></thead>
    <tbody>__SPK_ROWS__</tbody>
  </table>

  <h2>Clip Browser</h2>
  <div class="filters">
    <div class="row" id="genderFilters">
      <button class="chip active" data-gender="">All genders</button>
      <button class="chip" data-gender="M">Male</button>
      <button class="chip" data-gender="F">Female</button>
      <button class="chip" data-gender="U">Unknown</button>
    </div>
    <div class="row" id="speakerFilters"></div>
    <div class="row">
      <button class="chip active" data-status="review">Review</button>
      <button class="chip" data-status="hold">Hold</button>
      <button class="chip" data-status="">All statuses</button>
      <button class="chip active" data-bucket="">All lengths</button>
      <button class="chip" data-bucket="short">Short</button>
      <button class="chip" data-bucket="core">Core</button>
      <button class="chip" data-bucket="long">Long</button>
      <select id="recordingFilter">__REC_OPTS__</select>
      <input id="searchBox" type="search" placeholder="Search transcript, speaker, clip id..." />
    </div>
    <div class="row"><span class="count" id="clipCount"></span></div>
  </div>
  <div class="clips" id="clipList"></div>

  <h2>Processed Batches</h2>
  <table>
    <thead><tr><th>Batch</th><th>Recordings</th><th>Review / Total Clips</th><th>Review Hours</th><th>Speakers</th><th>HF Upload</th><th>Updated</th></tr></thead>
    <tbody>__BATCH_ROWS__</tbody>
  </table>

  <h2>Hold Reasons (QA Filter Audit)</h2>
  <div class="card">__HOLD_PILLS__</div>
</div>

<div class="playerbar">
  <div class="playerinner">
    <div>
      <button id="prevBtn">Prev</button>
      <button id="nextBtn">Next</button>
    </div>
    <div>
      <div class="now" id="nowPlaying">Select a clip to listen</div>
      <audio id="player" controls preload="none"></audio>
    </div>
  </div>
</div>

<script>
const CLIPS = __CLIPS_JSON__;
const SPEAKERS = __SPEAKERS_JSON__;
const state = { gender: "", speaker: "", status: "review", bucket: "", recording: "", q: "", index: -1, filtered: [] };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function speakerChips() {
  const box = document.getElementById("speakerFilters");
  const chips = ['<button class="chip active" data-speaker="">All speakers</button>'];
  for (const s of SPEAKERS) {
    chips.push(`<button class="chip" data-speaker="${esc(s.speaker_id)}">${esc(s.speaker_id)} · ${esc(s.gender)} · ${esc(s.review_min)}m</button>`);
  }
  box.innerHTML = chips.join("");
}

function matches(c) {
  if (state.gender && c.gender !== state.gender) return false;
  if (state.speaker && c.speaker_id !== state.speaker) return false;
  if (state.status && c.status !== state.status) return false;
  if (state.bucket && c.length_bucket !== state.bucket) return false;
  if (state.recording && c.recording_id !== state.recording) return false;
  if (state.q) {
    const hay = `${c.id} ${c.speaker_id} ${c.recording_id} ${c.show} ${c.text} ${c.reason}`.toLowerCase();
    if (!hay.includes(state.q)) return false;
  }
  return true;
}

function renderClips() {
  state.filtered = CLIPS.filter(matches);
  document.getElementById("clipCount").textContent = `${state.filtered.length} clips shown · ${CLIPS.length} total in catalog`;
  const list = document.getElementById("clipList");
  if (!state.filtered.length) {
    list.innerHTML = '<div class="card muted">No clips match these filters.</div>';
    return;
  }
  list.innerHTML = state.filtered.map((c, i) => `
    <div class="clip" data-i="${i}">
      <button class="play" data-i="${i}" title="Play">▶</button>
      <div>
        <div class="meta">
          <code>${esc(c.speaker_id)}</code>
          <span class="badge g-${esc((c.gender || "u").toLowerCase())}">${esc(c.gender || "U")}</span>
          <span class="badge st-${esc(c.status || "review")}">${esc(c.status || "review")}</span>
          <span class="badge">${esc(c.length_bucket)} · ${esc(c.duration_sec)}s</span>
          <span class="muted">${esc(c.recording_id)}</span>
        </div>
        <div class="fa" dir="rtl">${esc(c.text || "")}</div>
        <div class="stats">HNR ${esc(c.hnr ?? "—")} · SNR ${esc(c.snr_proxy_db ?? "—")} dB · F0 ${esc(c.f0_hz ?? "—")} Hz · CPS ${esc(c.cps ?? "—")}${c.reason ? " · hold: " + esc(c.reason) : ""}</div>
      </div>
    </div>`).join("");
}

function setActiveButtons() {
  document.querySelectorAll("#genderFilters .chip").forEach(b => b.classList.toggle("active", b.dataset.gender === state.gender));
  document.querySelectorAll("#speakerFilters .chip").forEach(b => b.classList.toggle("active", b.dataset.speaker === state.speaker));
  document.querySelectorAll("[data-status]").forEach(b => b.classList.toggle("active", b.dataset.status === state.status));
  document.querySelectorAll("[data-bucket]").forEach(b => b.classList.toggle("active", b.dataset.bucket === state.bucket));
  document.querySelectorAll(".spk-row").forEach(r => r.classList.toggle("active", r.dataset.speaker === state.speaker));
}

function playIndex(i) {
  if (i < 0 || i >= state.filtered.length) return;
  state.index = i;
  const c = state.filtered[i];
  const player = document.getElementById("player");
  player.src = c.audio_rel;
  player.play().catch(() => {});
  document.getElementById("nowPlaying").innerHTML = `<code>${esc(c.speaker_id)}</code> · ${esc(c.gender)} · ${esc(c.duration_sec)}s · ${esc(c.id)}<div class="fa" dir="rtl">${esc(c.text || "")}</div>`;
  document.querySelectorAll(".clip").forEach(el => el.classList.toggle("active", Number(el.dataset.i) === i));
  const active = document.querySelector(".clip.active");
  if (active) active.scrollIntoView({ block: "nearest" });
}

speakerChips();
renderClips();

document.getElementById("genderFilters").addEventListener("click", e => {
  const b = e.target.closest("[data-gender]");
  if (!b) return;
  state.gender = b.dataset.gender;
  state.speaker = "";
  setActiveButtons();
  renderClips();
});
document.getElementById("speakerFilters").addEventListener("click", e => {
  const b = e.target.closest("[data-speaker]");
  if (!b) return;
  state.speaker = b.dataset.speaker;
  setActiveButtons();
  renderClips();
});
document.querySelectorAll("[data-status]").forEach(b => b.addEventListener("click", () => {
  state.status = b.dataset.status;
  setActiveButtons();
  renderClips();
}));
document.querySelectorAll("[data-bucket]").forEach(b => b.addEventListener("click", () => {
  state.bucket = b.dataset.bucket;
  setActiveButtons();
  renderClips();
}));
document.getElementById("recordingFilter").addEventListener("change", e => {
  state.recording = e.target.value;
  renderClips();
});
document.getElementById("searchBox").addEventListener("input", e => {
  state.q = e.target.value.trim().toLowerCase();
  renderClips();
});
document.getElementById("clipList").addEventListener("click", e => {
  const btn = e.target.closest("[data-i]");
  if (!btn) return;
  playIndex(Number(btn.dataset.i));
});
document.querySelectorAll(".spk-row").forEach(row => row.addEventListener("click", () => {
  state.speaker = row.dataset.speaker;
  state.gender = "";
  setActiveButtons();
  renderClips();
  document.getElementById("clipList").scrollIntoView({ behavior: "smooth", block: "start" });
}));
document.getElementById("prevBtn").addEventListener("click", () => playIndex(Math.max(0, state.index - 1)));
document.getElementById("nextBtn").addEventListener("click", () => playIndex(Math.min(state.filtered.length - 1, state.index + 1)));
document.getElementById("player").addEventListener("ended", () => {
  if (state.index + 1 < state.filtered.length) playIndex(state.index + 1);
});
document.addEventListener("keydown", e => {
  if (e.target.matches("input,select,textarea")) return;
  if (e.key === "ArrowRight") playIndex(Math.min(state.filtered.length - 1, Math.max(0, state.index) + 1));
  if (e.key === "ArrowLeft") playIndex(Math.max(0, state.index - 1));
  if (e.key === " ") {
    e.preventDefault();
    const p = document.getElementById("player");
    if (p.src) p.paused ? p.play() : p.pause();
  }
});
</script>
</body>
</html>
"""
