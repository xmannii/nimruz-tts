"""Private Mana staging, shared by Notebook 09 and the standalone GPU runner."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time
import zipfile
import zlib

import numpy as np
import soundfile as sf

from data.recover_neyshekar import (
    ASR_REV, SNAPSHOT, acoustics, classify, entries, fingerprint, make_recognizer, write_rows,
)
from nimruz_tts.eval_bench import wer_cer
from nimruz_tts.textnorm import normalize_for_scoring, normalize_for_tts

SOURCE = "MahtaFetrat/Mana-TTS"
REV = "698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f"
VAE_REV = "7936080b41163874f38610f46f438e2c0757f9fd"
VERSION = "mana09-v1"
PLAN = Path(__file__).with_name("mana09_plan.json")
META = ["file name", "duration", "match quality", "transcript"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(rows):
    """Stable across Parquet readers. Check selected positions, identity, label and text."""
    h = hashlib.sha256()
    for r in rows:
        fields = [r[k] for k in ("offset", "id", "text_hash", "source_quality")]
        h.update(json.dumps(fields, separators=(",", ":")).encode() + b"\n")
    return h.hexdigest()


def candidate(i, row):
    text = normalize_for_tts(row["transcript"], expand_numbers=True, keep_harakat=True)
    return dict(offset=i, id="mana:" + row["file name"], text=text, text_hash=fingerprint(text),
                source_quality=row["match quality"], source_seconds=float(row["duration"]))


def positions(spec):
    size = spec["rows"]
    packed = zlib.decompress(base64.b64decode(spec["mask"], validate=True))
    if len(packed) != (size + 7) // 8:
        raise ValueError("Corrupt position mask")
    return np.flatnonzero(np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[:size]).tolist()


def select(part, rows, spec):
    if not 17 <= part <= 69 or len(rows) != spec["rows"]:
        raise ValueError("Unexpected Mana part or size")
    selected = []
    for i in positions(spec):
        raw = rows[i]
        if (part == 17 and i < 867) or raw["match quality"] not in ("HIGH", "MIDDLE"):
            raise ValueError("Forbidden source row")
        selected.append(candidate(i, raw))
    if digest(selected) != spec["digest"] or len(selected) != spec["count"]:
        raise ValueError(f"Part {part} differs from pinned ID and transcript plan")
    return selected


def screen(audio, sr, row):
    from data.extract_latents import acoustic_metrics, resample_16k, trim_silence

    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not 8000 <= sr <= 96000:
        return None, {"reason": "invalid_audio"}
    m = dict(clip_share=float(np.mean(np.abs(x) >= .999)), original_seconds=len(x) / sr)
    # Source duration is approximate in some partitions. Measure the actual waveform.
    y = trim_silence(resample_16k(x, sr), margin_ms=160)
    dur = len(y) / 16000
    m["dur"] = round(dur, 4)
    if not 1.5 <= dur <= 18:
        return None, dict(m, reason="trimmed_duration")
    cps = len(row["text"].replace(" ", "")) / dur
    if not 2 <= cps <= 28 or not normalize_for_scoring(row["text"]).strip():
        return None, dict(m, reason="text_rate")
    peak = float(np.max(np.abs(y)))
    if peak < .01 or not np.isfinite(peak):
        return None, dict(m, reason="bad_level")
    m.update(acoustics(y), cps=round(cps, 2), hnr=round(acoustic_metrics(y)["hnr"], 4))
    if peak > .99:
        y *= .95 / peak
    return y, m


def decision(m):
    """Use the exact Notebook 08 decision, retaining reasons for review."""
    passed = classify({"control": False}, m) == "review"
    if passed:
        return "review", ""
    reasons = [k for k, bad in (
        ("cer", m["cer"] > .10), ("periodicity", m["periodicity"] < .80),
        ("contrast", m["contrast_db"] < 20), ("periodic_share", m["periodic_share"] < .60),
        ("active_share", m["active_share"] < .35), ("clipping", m["clip_share"] >= .001),
    ) if bad]
    return "hold", ",".join(reasons) or "invalid_score"


def encode_batch(vae, waves):
    """Right pad the causal encoder, then cut each output at its own patch boundary."""
    import torch
    lengths = [math.ceil(len(y) / vae.patch_samples) for y in waves]
    padded = np.zeros((len(waves), max(lengths) * vae.patch_samples), dtype=np.float32)
    for idx, y in enumerate(waves):
        padded[idx, :len(y)] = y
    frames = vae.encode_frames(padded).to(device="cpu", dtype=torch.float16)
    if frames.shape != (len(waves), max(lengths) * 4, 64) or not torch.isfinite(frames).all():
        raise ValueError("Bad AudioVAE output")
    return [frames[i, :n * 4].reshape(n, 4, 64).clone() for i, n in enumerate(lengths)]


def source_batches(file, part, spec, size):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(file)
    selected = select(part, pf.read(columns=META).to_pylist(), spec)
    wanted = {row["offset"]: row for row in selected}
    offset = 0
    for b in pf.iter_batches(batch_size=size, columns=["audio", "samplerate"]):
        samples = b.column(b.schema.get_field_index("audio"))
        rates = b.column(b.schema.get_field_index("samplerate"))
        chunk = []
        for j in range(len(b)):
            row = wanted.pop(offset, None)
            offset += 1
            if row is None:
                continue
            signal = samples[j]
            sr = rates[j].as_py()
            x = signal.values.to_numpy(zero_copy_only=False) if signal.is_valid else []
            chunk.append((x, int(sr or 0), row))
        if chunk:
            yield chunk
    if wanted or offset != spec["rows"]:
        raise ValueError("Truncated source data")


def process(file, part, spec, folder, recognize, vae, batch_size, workers):
    import torch
    from data.extract_latents import classify_speed

    rows, payload, examples = [], [], {}
    # CPU processing for the following group overlaps batched GPU inference.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(chunk):
            return [(r, pool.submit(screen, x, sr, r)) for x, sr, r in chunk]

        batches = iter(source_batches(file, part, spec, batch_size * 2))
        active = submit(next(batches, []))
        while active:
            following = submit(next(batches, []))
            ready = []
            for row, future in active:
                y, metrics = future.result()
                record = dict(row, part=part, approved=False, status="hold", **metrics)
                rows.append(record)
                if y is not None:
                    ready.append((record, y))
            ready.sort(key=lambda pair: len(pair[1]))
            passed = []
            for i in range(0, len(ready), batch_size):
                group = ready[i:i + batch_size]
                predictions = recognize([y for r, y in group])
                for (r, y), prediction in zip(group, predictions, strict=True):
                    r["wer"], r["cer"] = wer_cer(r["text"], prediction)
                    r["status"], r["reason"] = decision(r)
                    if r["status"] == "review":
                        passed.append((r, y))
                    key = fingerprint(VERSION + r["id"])
                    bucket = (r["source_quality"], r["status"])
                    if bucket not in examples or key < examples[bucket][0]:
                        examples[bucket] = key, r, y.copy()
            for i in range(0, len(passed), 4):
                group = passed[i:i + 4]
                patches = encode_batch(vae, [y for r, y in group])
                for (r, _), z in zip(group, patches, strict=True):
                    r.update(idx=len(payload), n_patches=len(z))
                    payload.append(dict(
                        id=r["id"], source="mana", speaker="mana:mana_spk0", lang="fa",
                        text=r["text"], text_harakat="", style="normal", dur=r["dur"],
                        hnr=r["hnr"], cps=r["cps"], speed=classify_speed(r["cps"]),
                        provenance=dict(part=part, revision=REV, source_quality=r["source_quality"]),
                        latents=z,
                    ))
            active = following
    if digest(rows) != spec["digest"]:
        raise ValueError("Incomplete Mana file")
    for key, r, y in examples.values():
        r["blind"] = key + ".wav"
        sf.write(folder / r["blind"], y, 16000, subtype="PCM_16")
    write_rows(folder / "scores.jsonl", rows)
    # Non-training filename. Promotion requires a separate reviewed conversion and G2P.
    torch.save(payload, folder / "candidates.pt")


def validate_rows(rows, spec, part):
    if len(rows) != spec["count"] or digest(rows) != spec["digest"]:
        raise ValueError(f"Partial or stale results for part {part}")
    indices = []
    for row in rows:
        if (row.get("part") != part or row.get("approved") is not False or
                row["text_hash"] != fingerprint(row["text"]) or
                row.get("status") not in {"review", "hold"}):
            raise ValueError("Invalid staged row")
        if row["status"] == "review":
            if decision(row)[0] != "review" or row["n_patches"] <= 0:
                raise ValueError("Invalid review metrics")
            indices.append(row["idx"])
        elif "idx" in row:
            raise ValueError("Held row in candidate shard")
    if sorted(indices) != list(range(len(indices))):
        raise ValueError("Non-contiguous candidate indices")


def verify(folder, spec, part, run_id):
    receipt = json.loads((folder / "complete.json").read_text())
    if receipt["run_id"] != run_id or receipt["part"] != part:
        raise ValueError("Resume output from different plan or version")
    rows = list(entries(folder / "scores.jsonl"))
    validate_rows(rows, spec, part)
    expected = {"scores.jsonl", "candidates.pt"} | {r["blind"] for r in rows if "blind" in r}
    if expected != set(receipt["files"]) or any(
            Path(f).name != f or sha(folder / f) != h for f, h in receipt["files"].items()):
        raise ValueError(f"Damaged output in part {part}")
    return rows


def report(work, rows, parts, plan, run_id):
    if len({r["id"] for r in rows}) != len(rows) or len({r["text_hash"] for r in rows}) != len(rows):
        raise ValueError("Duplicate ID or normalized text")
    total = sum(s["count"] for s in plan.values())
    complete = set(parts) == {int(k) for k in plan} and len(rows) == total
    review = [r for r in rows if r["status"] == "review"]
    stats = {}
    for quality in ("HIGH", "MIDDLE"):
        group = [r for r in review if r["source_quality"] == quality]
        stats[quality] = {"clips": len(group), "hours": round(sum(r["dur"] for r in group) / 3600, 4)}
    summary = dict(version=VERSION, run_id=run_id, source_revision=REV, baseline=SNAPSHOT,
                   asr_revision=ASR_REV, vae_revision=VAE_REV, complete=complete, parts=sorted(parts),
                   processed=len(rows), planned=total, review=len(review), held=len(rows)-len(review),
                   review_by_quality=stats, approved=0, approved_hours=0,
                   hold_reasons=dict(Counter(s for r in rows for s in r["reason"].split(",") if s)))
    write_rows(work / "review_queue.jsonl", review)
    samples = [r for r in rows if r.get("blind")]
    random.Random(42).shuffle(samples)
    with (work / "listening.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "transcript", "decision", "notes"])
        for r in samples:
            text = r["text"]
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            writer.writerow([f"parts/{r['part']:03d}/{r['blind']}", text, "", ""])
    write_rows(work / "listening_key.jsonl", samples)
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def download(part, cache):
    from huggingface_hub import hf_hub_download
    if not 17 <= part <= 69:
        raise ValueError("Out of scope Mana part")
    return Path(hf_hub_download(SOURCE, f"dataset/dataset_part_{part:03d}.parquet",
                                repo_type="dataset", revision=REV, token=False, local_dir=cache))


def prefetch(parts):
    # Each temporary download is isolated. At most current and next Parquet are on disk.
    with tempfile.TemporaryDirectory(prefix="mana09_") as t, ThreadPoolExecutor(1) as pool:
        it = iter(parts)
        def submit(p):
            return pool.submit(download, p, Path(t) / str(p))
        p = next(it, None)
        future = submit(p) if p else None
        while future:
            file = future.result()
            nxt = next(it, None)
            future = submit(nxt) if nxt else None
            yield p, file
            file.unlink()
            p = nxt


def run(work, batch_size=16, workers=3, max_parts=None):
    import torch
    from huggingface_hub import hf_hub_download
    from nimruz_tts.vae_encoder import AudioVAEV2Encoder

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a CUDA GPU before running Mana 09")
    if min(batch_size, workers, max_parts or 1) < 1 or max_parts == 0:
        raise ValueError("Use positive batch, worker and part limits")
    torch.set_num_threads(1)
    manifest = json.loads(PLAN.read_text())
    plan = manifest["parts"]
    if (manifest["source"] != REV or manifest["baseline"] != SNAPSHOT or
            set(plan) != {str(i) for i in range(17, 70)}):
        raise ValueError("Wrong plan or frozen split")
    run_id = VERSION + "-" + sha(PLAN)[:16]
    dest = work / "parts"
    dest.mkdir(parents=True, exist_ok=True)
    rows, done, todo = [], [], []
    for p in range(17, 70):
        path = dest / f"{p:03d}"
        if path.exists():
            rows.extend(verify(path, plan[str(p)], p, run_id))
            done.append(p)
        else:
            todo.append(p)
    print("GPU", torch.cuda.get_device_name(0), "resume", len(done), "remaining", len(todo), flush=True)
    if todo:
        recognize = make_recognizer()
        ckpt = hf_hub_download("openbmb/VoxCPM2", "audiovae.pth", revision=VAE_REV, token=False)
        vae = AudioVAEV2Encoder.from_checkpoint(ckpt, device="cuda")
        start = time.monotonic()
        processed = 0
        expected = sum(s["count"] for s in plan.values())
        with closing(prefetch(todo[:max_parts])) as downloads:
            for p, file in downloads:
                spec = plan[str(p)]
                path = dest / f"{p:03d}"
                with tempfile.TemporaryDirectory(dir=work, prefix=".pending-") as t:
                    tmp = Path(t)
                    process(file, p, spec, tmp, recognize, vae, batch_size, workers)
                    receipt = dict(run_id=run_id, part=p, files={f.name: sha(f) for f in tmp.iterdir()})
                    (tmp / "complete.json").write_text(json.dumps(receipt, indent=2))
                    finished = verify(tmp, spec, p, run_id)
                    tmp.rename(path)
                rows.extend(finished)
                done.append(p)
                processed += len(finished)
                elapsed = time.monotonic() - start
                remain = (expected-len(rows))*elapsed/processed/60
                hours = sum(r["dur"] for r in rows if r["status"] == "review") / 3600
                print(f"[{len(done)}/53] part {p} | {len(rows)}/{expected} | review {hours:.2f} h | "
                      f"{processed/elapsed:.2f} clips/s | est. remaining {remain:.1f} min", flush=True)
    summary = report(work, rows, done, plan, run_id)
    print(json.dumps(summary["review_by_quality"]), "complete", summary["complete"], "approved 0")
    if summary["complete"]:
        archive = work.parent / "pashmak_mana_09.zip"
        tmp = archive.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
            for f in sorted(work.rglob("*")):
                rel = f.relative_to(work)
                if f.is_file() and not f.is_symlink() and not any(k.startswith(".") for k in rel.parts):
                    z.write(f, str(rel))
        tmp.replace(archive)
        print("Private staged results", archive, "sha256", sha(archive))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-parts", type=int, help="Limit new parts for a smoke run. Resume without this flag.")
    args = parser.parse_args()
    run(args.out.resolve(), args.batch_size, args.workers, args.max_parts)
