"""Read-only Neyshekar recovery audit. No training flags or latent data are modified."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

from nimruz_tts.textnorm import normalize_for_scoring, normalize_for_tts

DATA = "xmanii/nimruz-caramel2-latents"
SNAPSHOT = "14a2ba1b60f06dd871ba24b5d54902ed578595cf"
RAW = "sananazari/Neyshekar"
RAW_REV = "4e3db589fd62b4b7a71e3570ba0b18a49368afeb"
ASR = "Nimruz/Nava"
ASR_REV = "9be99ea16642594c8978b7cdb657fa46d1f382ae"
LABELS = "phonemes_pashmak25_g2pv3.jsonl"
SOURCES = ("mana", "neyshekar", "cv22_sidon", "nava_yt", "yodas2_sidon")
# Project voice bank examples. Scope by stable recorder ID, never infer gender from F0.
BANK_CLIPS = (55, 76, 43, 87, 32, 7, 37, 54, 57)
VERSION = "neyshekar-review-v1"


def fingerprint(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()[:24]


def entries(path):
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def write_rows(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)
    temp.replace(path)


def hours(rows):
    return round(sum(r["dur"] for r in rows) / 3600, 6)


def select_pool(folder):
    """Freeze the exact pre-recovery split. Returning rows cannot move the validation set."""
    from train.dataset import validation_indices

    labels = {}
    for row in entries(folder / LABELS):
        if row["id"] in labels or not (row.get("exclude") or row.get("text_phoneme", "").strip()):
            raise ValueError("Bad or duplicate G2P label")
        labels[row["id"]] = row["text_hash"], bool(row.get("exclude"))
    eligible = []
    for source in SOURCES:
        for row in entries(folder / f"manifest_{source}.jsonl"):
            digest, skip = labels.pop(row["id"])
            if row["source"] != source or digest != fingerprint(row["text"]):
                raise ValueError(f"Stale label or wrong source for {row['id']}")
            if not skip:
                eligible.append(row)
    if labels:
        raise ValueError("Some G2P rows have no matching source")
    eligible.sort(key=lambda r: (r["shard"], r["idx"]))
    baseline = [r for r in eligible if r["hnr"] >= .70]
    selected, held = validation_indices(baseline, 32, 42)
    frozen = [{"id": baseline[i]["id"], "text_hash": fingerprint(baseline[i]["text"])} for i in selected]
    train = [r for r in eligible if r["text"].strip() not in held]
    kept = [r for r in train if r["hnr"] >= .70]
    ney = {r["id"]: r for r in train if r["source"] == "neyshekar"}
    bank = {ney[f"neyshekar:{i}"]["speaker"] for i in BANK_CLIPS}
    candidates = [r for r in ney.values() if r["hnr"] < .70]
    group = [r for r in candidates if r["speaker"] in bank]
    expected = (96, 75367, 17518, 7, 3745)
    actual = (len(held), len(kept), len(candidates), len(bank), len(group))
    if actual != expected:
        raise ValueError(f"Snapshot or split changed: expected {expected}, got {actual}")
    passing = defaultdict(list)
    for row in ney.values():
        if row["hnr"] >= .70:
            passing[row["speaker"]].append(row)
    # Retain same-source controls, including underrepresented recorders.
    controls = [r for rows in passing.values() for r in sorted(rows, key=lambda x: fingerprint(x["id"]))[:4]]
    pool = {}
    for r in candidates + controls:
        pool[r["id"]] = dict(r, text_hash=fingerprint(r["text"]), bank_group=r["speaker"] in bank,
                             control=r["hnr"] >= .70, margin_ms=160 if "cps" in r else 120)
    summary = dict(version=VERSION, snapshot=SNAPSHOT, raw_rev=RAW_REV, asr_rev=ASR_REV,
                   validation=len(frozen), baseline_clips=len(kept), baseline_h=hours(kept),
                   bank_group_clips=len(group), bank_group_h=hours(group), candidates=len(candidates),
                   candidate_h=hours(candidates), controls=len(controls))
    return pool, frozen, summary


def acoustics(samples):
    """Use equal-length comparisons at all lags. F0 is descriptive, never a selection rule."""
    y = np.asarray(samples, dtype=np.float32)
    if y.ndim != 1 or len(y) < 16000 or not np.isfinite(y).all():
        raise ValueError("Expected at least a second of finite 16 kHz mono speech")
    w, hop, lo, hi = 480, 160, 40, 246
    b = signal.sosfilt(signal.butter(3, [80, 3400], btype="bandpass", fs=16000, output="sos"), y)
    windows = np.lib.stride_tricks.sliding_window_view(b, w + hi)[::hop]
    rms = np.sqrt(np.mean(windows[:, :w] ** 2, axis=1))
    active = windows[rms > max(.008, .22 * np.percentile(rms, 90))]
    inner = np.lib.stride_tricks.sliding_window_view(y[2560:-2560], 400)[::hop]
    level = 10 * np.log10(np.mean(inner**2, axis=1) + 1e-14)
    q10, q90 = np.percentile(level, [10, 90])
    result = dict(contrast_db=float(q90 - q10), active_share=len(active) / len(windows),
                  periodicity=0., periodic_share=0., pitch_hz=None)
    if len(active) < 8:
        return result
    first = active[:, :w] - active[:, :w].mean(axis=1, keepdims=True)

    def rolling(x):
        c = np.pad(np.cumsum(x, axis=1), ((0, 0), (1, 0)))
        return c[:, w:] - c[:, :-w]

    energy = np.maximum(rolling(active**2) - rolling(active)**2 / w, 1e-12)
    # FFT length 768 >= 480 + 246. All evaluated lags have 480 overlapping samples.
    product = fft.rfft(active, 768) * np.conj(fft.rfft(first, 768))
    cross = fft.irfft(product, 768)[:, :hi + 1]
    corr = np.clip(cross / np.sqrt(energy[:, :1] * energy), -1, 1)
    peak = corr[:, lo:].max(axis=1)
    mid = corr[:, lo:hi]
    strong = ((mid > corr[:, lo-1:hi-1]) & (mid >= corr[:, lo+1:hi+1]) &
              (mid >= np.maximum(.60, .93 * peak[:, None])))
    found = strong.any(axis=1)
    hz = 16000 / (lo + strong.argmax(axis=1)[found])
    return dict(result, periodicity=float(np.median(peak)), periodic_share=float(found.mean()),
                pitch_hz=float(np.median(hz)) if len(hz) >= 8 else None)


def prepare(row, original):
    from data.extract_latents import resample_16k, trim_silence

    if "neyshekar:" + str(original["speaker_id"]) != row["speaker"]:
        raise ValueError("recorder_mismatch")
    raw_text = normalize_for_tts(original["text"], expand_numbers=True, keep_harakat=True)
    if fingerprint(raw_text) != row["text_hash"]:
        raise ValueError("source_text_mismatch")
    audio = original["audio"]
    data = audio["bytes"] if isinstance(audio, dict) else audio
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    if not x.size or not np.isfinite(x).all():
        raise ValueError("invalid_audio")
    clip_share = float(np.mean(np.abs(x) >= .999))
    y = trim_silence(resample_16k(x, sr), margin_ms=row["margin_ms"])
    if abs(len(y) / 16000 - row["dur"]) > .025:
        raise ValueError("duration_mismatch")
    return y, dict(acoustics(y), clip_share=clip_share)


def classify(row, metrics):
    """Conservative review queue. All decisions still require a listener."""
    if row["control"]:
        return "control"
    if (metrics["cer"] <= .10 and metrics["periodicity"] >= .80 and
            metrics["contrast_db"] >= 20 and metrics["periodic_share"] >= .60 and
            metrics["active_share"] >= .35 and metrics["clip_share"] < .001):
        return "review"
    return "hold"


def record(row, metrics, status):
    return {**{k: row[k] for k in ("id", "speaker", "text_hash", "dur", "hnr", "bank_group", "control")},
            "status": status, "approved": False, "version": VERSION, **metrics}


def make_recognizer():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU and run again.")
    processor = AutoProcessor.from_pretrained(ASR, revision=ASR_REV, token=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        ASR, revision=ASR_REV, token=False, dtype=torch.float16, use_safetensors=True
    ).to("cuda").eval()

    @torch.inference_mode()
    def transcribe(audio):
        features = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        ids = model.generate(features.input_features.to("cuda", dtype=model.dtype),
                             attention_mask=features.attention_mask.to("cuda"),
                             language="persian", task="transcribe", do_sample=False,
                             num_beams=1, max_new_tokens=224)
        return processor.batch_decode(ids, skip_special_tokens=True)

    return transcribe


def score_file(file, pool, recognize, audio_dir, batch_size=8):
    import pyarrow.parquet as pq
    from nimruz_tts.eval_bench import wer_cer

    scores, pending, examples = [], [], {}
    seen = set()

    def flush():
        if not pending:
            return
        texts = recognize([sample for _, sample, _ in pending])
        for (row, sample, metrics), text in zip(pending, texts, strict=True):
            if not normalize_for_scoring(row["text"]).replace(" ", ""):
                scores.append(record(row, {}, "invalid_transcript"))
                continue
            wer, cer = wer_cer(row["text"], text)
            metrics.update(cer=cer, wer=wer)
            status = classify(row, metrics)
            result = record(row, metrics, status)
            scores.append(result)
            # One stable blind example per group and decision in each file.
            bucket = (row["bank_group"], status)
            key = fingerprint(VERSION + row["id"])
            if bucket not in examples or key < examples[bucket][0]:
                examples[bucket] = (key, result, sample.copy())
        pending.clear()

    columns = ["id", "speaker_id", "text", "audio"]
    for batch in pq.ParquetFile(file).iter_batches(batch_size=32, columns=columns):
        for original in batch.to_pylist():
            uid = f"neyshekar:{original['id']}"
            if uid not in pool:
                continue
            if uid in seen:
                raise ValueError("Duplicate raw row " + uid)
            seen.add(uid)
            row = pool[uid]
            try:
                y, m = prepare(row, original)
            except (ValueError, TypeError, sf.LibsndfileError) as error:
                msg = str(error)
                reason = msg if msg in {"source_text_mismatch", "recorder_mismatch", "duration_mismatch"} else "decode_error"
                scores.append(record(row, {}, reason))
                continue
            pending.append((row, y, m))
            if len(pending) == batch_size:
                flush()
    flush()
    audio_dir.mkdir(parents=True, exist_ok=True)
    for key, result, waveform in examples.values():
        name = f"{key}.wav"
        sf.write(audio_dir / name, waveform, 16000, subtype="PCM_16")
        result["blind_file"] = name
    return scores


def report(folder, pool, plan, complete=False):
    results = {}
    for p in sorted((folder / "parts").glob("*.jsonl")):
        for r in entries(p):
            uid = r["id"]
            if uid in results or r["version"] != VERSION or r["approved"] is not False:
                raise ValueError("Duplicate, incompatible or modified recovery record")
            expected = pool[uid]
            if any(expected[k] != r[k] for k in ("text_hash", "speaker", "control", "hnr", "dur", "bank_group")):
                raise ValueError("Recovery row does not match frozen pool")
            if r["control"] and r["status"] == "review":
                raise ValueError("Control leaked into review queue")
            if r.get("blind_file") and not (folder / "blind" / r["blind_file"]).is_file():
                raise ValueError("Resume needs both the saved parts and blind examples")
            results[uid] = r
    if complete and len(results) != len(pool):
        raise ValueError(f"Only {len(results)}/{len(pool)} IDs matched. Do not release a partial queue.")
    queue = [r for r in results.values() if r["status"] == "review"]
    queue.sort(key=lambda r: (not r["bank_group"], r["cer"], -r["periodicity"], r["id"]))
    priority = [r for r in queue if r["bank_group"]]
    summary = dict(plan, processed=len(results), complete=complete,
                   outcomes=dict(Counter(r["status"] for r in results.values())),
                   review_clips=len(queue), review_h=hours(queue), approved_h=0,
                   bank_group_review_clips=len(priority), bank_group_review_h=hours(priority))
    if complete:
        write_rows(folder / "review_queue.jsonl", queue)
        listen = sorted((r for r in results.values() if "blind_file" in r), key=lambda r: r["blind_file"])
        with (folder / "listening.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "reference_text", "verdict", "notes"])
            for r in listen:
                writer.writerow([r["blind_file"], pool[r["id"]]["text"], "", ""])
        write_rows(folder / "listening_key.jsonl", listen)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run(folder, token):
    from huggingface_hub import HfApi, hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    parts = folder / "parts"
    parts.mkdir(exist_ok=True)
    api = HfApi(token=token)
    info = api.dataset_info(DATA, revision=SNAPSHOT)
    if not info.private or info.sha != SNAPSHOT:
        raise RuntimeError("Private dataset revision could not be verified")
    with tempfile.TemporaryDirectory() as tmp:
        for name in [LABELS] + [f"manifest_{s}.jsonl" for s in SOURCES]:
            hf_hub_download(DATA, name, repo_type="dataset", revision=SNAPSHOT, token=token, local_dir=tmp)
        pool, frozen, plan = select_pool(Path(tmp))
    write_rows(folder / "validation_frozen.jsonl", frozen)
    files = sorted(f for f in api.list_repo_files(RAW, repo_type="dataset", revision=RAW_REV, token=False)
                   if f.startswith("data/train-") and f.endswith(".parquet"))
    if len(files) != 22:
        raise ValueError("Unexpected Neyshekar training file count")
    print("Verified input", plan, flush=True)
    if (folder / "review_queue.jsonl").exists() and not all((parts / (Path(f).stem + ".jsonl")).exists() for f in files):
        raise RuntimeError("Incomplete saved outputs. Restore the original parts or use a fresh folder.")
    recognize = None
    for num, f in enumerate(files, 1):
        part = parts / (Path(f).stem + ".jsonl")
        if not part.is_file():
            if recognize is None:
                recognize = make_recognizer()
            with tempfile.TemporaryDirectory() as temp:
                path = hf_hub_download(RAW, f, repo_type="dataset", revision=RAW_REV,
                                       local_dir=temp, token=False)
                records = score_file(path, pool, recognize, folder / "blind")
                if not records or not any("cer" in r for r in records):
                    raise RuntimeError(f"No scored matches in {f}. Check source metadata before continuing.")
                write_rows(part, records)
        summary = report(folder, pool, plan)
        print(f"[{num}/22] {summary['processed']}/{len(pool)} | for review {summary['review_h']:.2f} h"
              f" | priority subset {summary['bank_group_review_h']:.2f} h | {summary['outcomes']}", flush=True)
    return report(folder, pool, plan, complete=True)
