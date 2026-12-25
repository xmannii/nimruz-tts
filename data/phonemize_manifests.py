"""Generate a compact `phonemes_negara_v71_r4.jsonl` sidecar for all Persian clips in a latent dataset dir.

Zero audio re-extraction and zero rewriting of `.pt` latent shards: writes one ~5 MB JSONL mapping
`clip_id -> text_phoneme` that `CaramelLatentDataset(text_mode='phoneme')` loads automatically.

Example:
    python -m data.phonemize_manifests \
        --data-dir /tmp/latents_fa \
        --negara-dir weights/negara-g2p-v7.1 \
        --device cuda \
        --batch-size 128 \
        --push-to-hub xmanii/nimruz-caramel2-latents
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

import torch

from nimruz_tts.g2p_negara import DEFAULT_NEGARA_DIR, NegaraG2P, has_persian, normalize_mixed_text, surface_words

_PAUSE_TAG_RE = re.compile(r"<p:\d{2,4}>")


def collect_persian_rows(data_dir: Path, exclude_sources: set[str] | None = None) -> List[tuple[str, str]]:
    """Read clip IDs and texts from manifest_*.jsonl (preferred) or shard_*.pt."""
    rows: List[tuple[str, str]] = []
    seen: set[str] = set()
    excluded = exclude_sources or set()

    manifests = sorted(data_dir.glob("manifest_*.jsonl"))
    if manifests:
        for mf in manifests:
            with mf.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    cid = r["id"]
                    if cid in seen:
                        continue
                    seen.add(cid)
                    if r.get("source") in excluded or r.get("source") == "caramel2_replay" or r.get("lang") == "en":
                        continue
                    text = str(r.get("text", "")).strip()
                    if text:
                        rows.append((cid, text))
        return rows

    for sf in sorted(data_dir.glob("shard_*.pt")):
        shard_rows = torch.load(sf, map_location="cpu", weights_only=False)
        for r in shard_rows:
            cid = r["id"]
            if cid in seen:
                continue
            seen.add(cid)
            if r.get("source") in excluded or r.get("source") == "caramel2_replay" or r.get("lang") == "en":
                continue
            text = str(r.get("text", "")).strip()
            if text:
                rows.append((cid, text))
    return rows


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def frontend_fingerprint(model_dir: Path, head: Path | None, num_beams: int,
                         phonemize_latin: bool, tag_latin: bool,
                         parsbert_dir: Path | None = None) -> str:
    """Bind a resumable label to the converter, weights and decoding options."""
    h = hashlib.sha256()
    h.update(json.dumps([num_beams, phonemize_latin, tag_latin, "normalize=True", bool(parsbert_dir)]).encode())
    pkg = Path(__file__).resolve().parents[1] / "nimruz_tts"
    files = [(name, pkg / name) for name in
             ("g2p_negara.py", "ezafe_head.py", "parsbert_ezafe.py", "fa_pronunciation.py", "textnorm.py")
             if (pkg / name).exists()]
    files.extend((p.name, p) for p in sorted(model_dir.glob("*"))
                 if p.is_file() and p.suffix in {".safetensors", ".bin", ".json", ".model", ".txt"})
    if head is not None:
        files.append(("ezafe_head", head))
    if parsbert_dir is not None:
        files.extend(
            (f"parsbert/{p.name}", p)
            for p in sorted(parsbert_dir.glob("*"))
            if p.is_file() and p.suffix in {".safetensors", ".bin", ".json", ".txt"}
        )
    for name, path in files:
        with path.open("rb") as stream:
            h.update(name.encode() + b"\0" + hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def check_label(text: str, phones: str, phonemize_latin: bool = False) -> bool:
    """Flag severe mismatches for manual review before publishing labels."""
    cleaned = _PAUSE_TAG_RE.sub(" ", phones.replace("<en>", "").replace("</en>", ""))
    if not cleaned.strip() or has_persian(cleaned):
        return False
    src_text = _PAUSE_TAG_RE.sub(" ", text)
    src = surface_words(normalize_mixed_text(src_text))
    n = len(src)
    m = len(cleaned.split())
    latin_bonus = 3 * sum(1 for w in src if any("a" <= c.lower() <= "z" for c in w)) if phonemize_latin else 0
    return m <= n + max(1, n // 8) + latin_bonus and m >= n - src.count("ی") - max(1, n // 5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phonemize Persian latent manifests with Negara / G2P-v5")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--negara-dir", type=Path, default=DEFAULT_NEGARA_DIR)
    parser.add_argument("--ezafe-head", type=Path, help="Use the same trained G2P-v4.1 Ezafe head as the API")
    parser.add_argument("--parsbert-dir", type=Path, default=None, help="Use Nimruz G2P-v5 ParsBERT-ZWNJ dir (e.g. weights/nimruz-g2p-v5)")
    parser.add_argument("--out", type=Path, default=None, help="Output JSONL (default: <data-dir>/phonemes_negara_v71_r4.jsonl)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional HF dataset repo to upload sidecar JSONL")
    parser.add_argument("--quarantine-fraction", type=float, default=0.0,
                        help="Exclude up to this share of suspect labels instead of failing (default strict)")
    parser.add_argument("--phonemize-latin", action="store_true",
                        help="Convert inline Latin/English spans inside Persian sentences into collision-free Negara phonemes")
    parser.add_argument("--tag-latin", action="store_true",
                        help="Wrap inline Latin/English spans at source segment boundaries with <en>...</en> (Arm B compact format)")
    parser.add_argument("--exclude-sources", type=str, default="",
                        help="Optional comma-separated source names to skip when phonemizing (e.g. cv22_sidon,yodas2_sidon,nava_yt)")
    args = parser.parse_args()
    if args.phonemize_latin and args.tag_latin:
        parser.error("Cannot enable both --phonemize-latin and --tag-latin")
    if not 0 <= args.quarantine_fraction <= 1:
        parser.error("quarantine-fraction must be in [0,1]")
    historical = {"phonemes_negara_v71_r4.jsonl", "phonemes_pashmak25_g2pv3.jsonl",
                  "phonemes_pashmak3_g2pv3_v2.jsonl", "phonemes_pashmak4_g2pv41.jsonl"}
    if (args.ezafe_head or args.parsbert_dir) and (not args.out or args.out.name in historical):
        parser.error("--ezafe-head / --parsbert-dir requires a dedicated --out file, separate from historic caches")

    out_path = args.out or (args.data_dir / "phonemes_negara_v71_r4.jsonl")
    frontend_id = frontend_fingerprint(args.negara_dir, args.ezafe_head, args.num_beams,
                                       args.phonemize_latin, args.tag_latin,
                                       parsbert_dir=args.parsbert_dir)
    print(f"Frontend SHA-256: {frontend_id}", flush=True)
    exclude_sources = {s.strip() for s in args.exclude_sources.split(",") if s.strip()}
    rows = collect_persian_rows(args.data_dir, exclude_sources=exclude_sources)
    if not rows:
        raise RuntimeError(f"No Persian clips found in {args.data_dir}")

    # A transcript alone cannot distinguish the old frontend from a newly trained head.
    pending_path = out_path.with_suffix(".partial")
    input_hash = {cid: fingerprint(t) for cid, t in rows}
    existing: Dict[str, str] = {}
    for path in (pending_path, out_path):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        if path == pending_path and not line.endswith("\n"):
                            break
                        raise
                    if (rec.get("frontend_sha256") == frontend_id and rec["id"] in input_hash
                            and rec.get("text_hash") == input_hash[rec["id"]]):
                        existing[rec["id"]] = rec["text_phoneme"]

    todo = [(cid, txt) for cid, txt in rows if cid not in existing]
    print(f"Found {len(rows):,} Persian clips ({len(existing):,} already done, {len(todo):,} remaining).", flush=True)

    if todo:
        g2p = NegaraG2P(checkpoint_dir=args.negara_dir, device=args.device, num_beams=args.num_beams,
                        ezafe_head_path=args.ezafe_head, parsbert_dir=args.parsbert_dir)
        t0 = time.monotonic()
        chunk_size = max(args.batch_size * 8, 512)
        if pending_path.exists() and pending_path.stat().st_size:
            with pending_path.open("rb+") as partial:
                partial.seek(-1, 2)
                if partial.read(1) != b"\n":
                    partial.seek(0)
                    partial.truncate(partial.read().rfind(b"\n") + 1)
        with pending_path.open("a", encoding="utf-8") as out_f:
            for start in range(0, len(todo), chunk_size):
                chunk = todo[start : start + chunk_size]
                cids = [c[0] for c in chunk]
                txts = [c[1] for c in chunk]
                phones = g2p.convert_batch(
                    txts,
                    normalize=True,
                    batch_size=args.batch_size,
                    phonemize_latin=args.phonemize_latin,
                    tag_latin=args.tag_latin,
                )
                for cid, ph in zip(cids, phones, strict=True):
                    existing[cid] = ph
                    rec = {"id": cid, "text_hash": input_hash[cid], "text_phoneme": ph,
                           "frontend_sha256": frontend_id}
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done = start + len(chunk)
                elapsed = time.monotonic() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                print(
                    f"  [{done:6,}/{len(todo):6,}] {rate:6.1f} clips/s | elapsed={elapsed:.1f}s | eta={eta:.1f}s",
                    flush=True,
                )

    flagged = [
        (cid, txt, existing[cid])
        for cid, txt in rows
        if not check_label(txt, existing[cid], phonemize_latin=args.phonemize_latin)
    ]
    if flagged:
        review = out_path.with_suffix(".review.tsv")
        with review.open("w", encoding="utf-8") as f:
            for row in flagged:
                print(*row, sep="\t", file=f)
        if len(flagged) > len(rows) * args.quarantine_fraction:
            raise RuntimeError(f"{len(flagged)} suspect labels. Inspect {review} before training.")
        print(f"Excluding {len(flagged)} suspect labels. See {review}", flush=True)
    excluded = {cid for cid, _, _ in flagged}
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for cid, txt in rows:
            rec = {"id": cid, "text_hash": input_hash[cid], "text_phoneme": existing[cid],
                   "frontend_sha256": frontend_id}
            if cid in excluded:
                rec["exclude"] = True
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    pending_path.unlink(missing_ok=True)
    print(f"Saved Negara v7.1 phoneme sidecar to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        if not api.dataset_info(args.push_to_hub).private:
            raise RuntimeError("Refusing to upload transcripts to a public dataset")
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=out_path.name,
            repo_id=args.push_to_hub,
            repo_type="dataset",
        )
        print(f"[hub] Uploaded {out_path.name} to {args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
