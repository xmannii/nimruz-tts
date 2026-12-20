"""Build zero-leakage train/val JSONL data for Nimruz G2P-v2 (fine-tuning Negara v7.1).

Combines:
1. High-confidence R5-repaired Persian clauses mined across Mana, Neyshekar, and Nava YT
   (filtering out suspect alignments and strictly excluding every held-out gold eval
   sentence and every clause from `eval/prompts_fa_50.jsonl`).
2. Handcrafted, alphabet-verified Iranian Persian gold pairs (`data/g2p_v2_gold.py`)
   covering homographs, Tehran colloquialisms/contractions, ordinals, Ezafe, and tech vocab.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set

from data.g2p_v2_gold import GOLD_EVAL_PAIRS, GOLD_TRAIN_PAIRS, VALID_NEGARA_CHARS, validate_gold_sets
from nimruz_tts.g2p_negara import (
    DEFAULT_NEGARA_DIR,
    NegaraG2P,
    aligned_words,
    normalize_mixed_text,
    split_preserving_segments,
    suspect,
)


def _sealed_clauses(prompts_path: Path) -> Set[str]:
    banned: Set[str] = {surf for _, surf, _ in GOLD_EVAL_PAIRS}
    if prompts_path.exists():
        for line in prompts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            txt = json.loads(line)["text"]
            norm = normalize_mixed_text(txt)
            for kind, val in split_preserving_segments(norm):
                if kind == "persian":
                    banned.add(val)
    return banned


def extract_balanced_clauses(
    manifests: List[Path],
    max_clauses: int,
    banned: Set[str],
    seed: int,
) -> List[str]:
    by_src: Dict[str, List[str]] = {}
    seen: Set[str] = set(banned)
    for path in sorted(manifests):
        if "replay" in path.name:
            continue
        src = path.stem.removeprefix("manifest_")
        pool = by_src.setdefault(src, [])
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("lang", "fa") != "fa":
                    continue
                norm = normalize_mixed_text(row["text"])
                for kind, val in split_preserving_segments(norm):
                    if kind != "persian" or val in seen:
                        continue
                    words = aligned_words(val)
                    if not (2 <= len(words) <= 18):
                        continue
                    seen.add(val)
                    pool.append(val)

    rng = random.Random(seed)
    for pool in by_src.values():
        rng.shuffle(pool)

    # Round-robin draw across sources so formal (Mana), conversational (Neyshekar),
    # and YouTube (Nava) are cleanly balanced.
    chosen: List[str] = []
    sources = sorted(by_src)
    cursors = {s: 0 for s in sources}
    while max_clauses <= 0 or len(chosen) < max_clauses:
        progressed = False
        for s in sources:
            if cursors[s] < len(by_src[s]):
                chosen.append(by_src[s][cursors[s]])
                cursors[s] += 1
                progressed = True
                if max_clauses > 0 and len(chosen) >= max_clauses:
                    break
        if not progressed:
            break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSONL train/val dataset for Nimruz G2P-v2")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dir containing manifest_*.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for train/val JSONLs")
    parser.add_argument("--negara-dir", type=Path, default=DEFAULT_NEGARA_DIR)
    parser.add_argument("--prompts-50", type=Path, default=Path("eval/prompts_fa_50.jsonl"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-clauses", type=int, default=18000)
    parser.add_argument("--gold-repeat", type=int, default=14)
    parser.add_argument("--val-corpus-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    validate_gold_sets()

    import torch

    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        dev = args.device

    manifests = sorted(args.data_dir.glob("manifest_*.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"No manifest_*.jsonl found in {args.data_dir}")

    banned = _sealed_clauses(args.prompts_50)
    clauses = extract_balanced_clauses(manifests, args.max_clauses, banned, args.seed)
    print(f"Mining R5 phonemes for {len(clauses)} clauses on {dev} (excluded {len(banned)} sealed eval clauses)...", flush=True)

    g2p = NegaraG2P(checkpoint_dir=args.negara_dir, device=dev, num_beams=1)
    phones = g2p.phonemize_persian_spans(clauses, batch_size=args.batch_size)

    mined: List[Dict[str, str]] = []
    dropped = 0
    for surf, ph in zip(clauses, phones):
        if suspect(surf, ph) or (set(ph) - VALID_NEGARA_CHARS):
            dropped += 1
            continue
        if len(aligned_words(surf)) != len(ph.split()):
            dropped += 1
            continue
        mined.append({"surface": surf, "phoneme": ph, "source": "r5_mined"})

    rng = random.Random(args.seed)
    rng.shuffle(mined)
    n_val = min(args.val_corpus_size, max(1, len(mined) // 20))
    val_corpus = mined[:n_val]
    train_rows = mined[n_val:]

    # Upsample handcrafted Iranian Persian gold pairs (~12-15% of each epoch)
    for cat, surf, ph in GOLD_TRAIN_PAIRS:
        for _ in range(args.gold_repeat):
            train_rows.append({"surface": surf, "phoneme": ph, "source": f"gold_{cat}"})
    rng.shuffle(train_rows)

    val_gold = [{"surface": surf, "phoneme": ph, "source": f"gold_{cat}"} for cat, surf, ph in GOLD_EVAL_PAIRS]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("train.jsonl", train_rows),
        ("val.jsonl", val_corpus),
        ("val_gold.jsonl", val_gold),
    ):
        (args.out_dir / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
    print(
        f"Built Nimruz G2P-v2 dataset in {args.out_dir}: "
        f"train={len(train_rows)} (mined={len(mined) - n_val} + gold={len(GOLD_TRAIN_PAIRS)}x{args.gold_repeat}), "
        f"val_corpus={len(val_corpus)}, val_gold={len(val_gold)}, dropped={dropped}",
        flush=True,
    )


if __name__ == "__main__":
    main()
