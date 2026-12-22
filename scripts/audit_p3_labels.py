"""Read-only comparison of the Dec 22 Pashmak-3 label snapshot with the serving frontend.

Reads local manifests and cached phone strings, never raw audio, latent shards or model targets.
A changed phone string is a disagreement, not a determination of the spoken pronunciation.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SNAPSHOT = "e361559978625c5b7ea37b24f587876ba8a57414"
PHONE_SHA = "9322d091934f2afc2a97a4beb19c88b21e72d77a3638a970e5c6c3cece5b5e7f"
POOL = ("mana", "neyshekar", "cv22_sidon", "nava_yt", "yodas2_sidon")


def read(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(meta, base):
    sidecar = meta / "phonemes_pashmak3_g2pv3_v2.jsonl"
    if digest(sidecar) != PHONE_SHA:
        raise ValueError("Expected the exact e3615599 phoneme cache")
    labels = {r["id"]: r for r in read(sidecar)}
    frozen = {r["text_hash"] for r in read(meta / "validation_frozen.jsonl")}
    allow = {r["id"]: r["text_hash"] for r in read(meta / "allowlist_neyshekar_v1.jsonl")
             if r["approved"] and not r.get("control")}
    items, hashes = {}, {}
    for src in POOL:
        path = meta / f"manifest_{src}.jsonl"
        if not path.exists():
            path = base / path.name
        hashes[path.name] = digest(path)
        for row in read(path):
            key = row["id"]
            if row.get("lang") == "en":
                continue
            label = labels[key]
            surface = row["text"].strip()
            fp = hashlib.sha256(surface.encode()).hexdigest()[:24]
            if fp != label["text_hash"] or (key in allow and fp != allow[key]):
                raise ValueError(f"Stale text for {key}")
            if label.get("exclude") or fp in frozen:
                continue
            if float(row.get("hnr", 1)) < 0.70 and key not in allow:
                continue
            if key in items:
                raise ValueError(f"Duplicate manifest id {key}")
            items[key] = dict(id=key, text=surface, src=src, old=label["text_phoneme"],
                              shard=row["shard"], seconds=row["dur"], speaker=row["speaker"],
                              recovered=key in allow, latin=bool(re.search("[A-Za-z]", surface)))
    if len(items) != 112416 or len(frozen) != 96 or sum(r["recovered"] for r in items.values()) != 11478:
        raise ValueError("The reconstructed pool does not match the main run")
    return list(items.values()), hashes


def compare(old, new):
    if old == new:
        return "same"
    a, b = (re.findall("[A-Za-z]+", s) for s in (old, new))
    if "".join(a) == "".join(b):
        return "punctuation_or_spacing"
    if len(a) == len(b) and all(x == y or x in (y+"e", y+"ye") or y in (x+"e", x+"ye")
                                for x, y in zip(a, b)):
        return "only_e_or_ye_edits"
    return "other_phone_changes"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=ROOT / "outputs/stability_review")
    ap.add_argument("--base", type=Path, default=ROOT / "outputs/mana09/hub_base")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=314159)
    args = ap.parse_args()
    items, hashes = load(args.dir / "metadata", args.base)
    pool = Counter(r["src"] for r in items)
    latin = [r for r in items if r["latin"]]
    rng = random.Random(args.seed)
    sample = rng.sample(items, args.n)
    # Separate stress sample, with no double-counting in overall percentages.
    extra = rng.sample(latin, min(len(latin), 256))
    batch = list({r["id"]: r for r in sample + extra}.values())
    batch.sort(key=lambda r: len(r["text"]))
    print("Pool", pool, "Latin", len(latin), "duration", sum(r["seconds"] for r in items)/3600, flush=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(3)
    from nimruz_tts.g2p_negara import NegaraG2P
    head = ROOT / "weights/nimruz-g2p-v4-ezafe/ezafe_head.pt"
    g = NegaraG2P(ROOT / "weights/nimruz-g2p-v3", device="cpu", num_beams=1, ezafe_head_path=head)
    if g.ezafe_mode != "head":
        raise ValueError("v4.1 head is required")
    for start in range(0, len(batch), 128):
        rows = batch[start:start + 128]
        pred = g.convert_batch([r["text"] for r in rows], batch_size=32, normalize=True, phonemize_latin=True)
        for row, ph in zip(rows, pred, strict=True):
            row["new"] = ph
            row["change"] = compare(row["old"], ph)
        print("Compared", start + len(rows), flush=True)
    def summary(rows):
        return dict(n=len(rows), edits=Counter(r["change"] for r in rows))
    result = dict(revision=SNAPSHOT, phoneme_sha256=PHONE_SHA, head_sha256=digest(head),
                  manifests=hashes, seed=args.seed, pool=pool, latin_pool=len(latin),
                  hours=sum(r["seconds"] for r in items)/3600, random=summary(sample),
                  sources={s: summary([r for r in sample if r["src"] == s]) for s in POOL},
                  latin_stress=summary(extra), thresholds=[g.ezafe_add_threshold, g.ezafe_remove_threshold])
    for name, rows in [("sample", sample), ("latin_stress", extra)]:
        with (args.dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
    (args.dir / "label_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
