"""Build training/validation JSONL data for Nimruz G2P-v2 (fine-tuning Negara v7.1).

Combines:
1. High-confidence R5-repaired Persian clauses mined from manifest_*.jsonl (filtering
   out suspect alignments so the neural model learns clean Iranian spoken Persian,
   Ezafe, and homograph disambiguation natively without needing post-hoc overlays).
2. Curated Iranian Persian gold examples (colloquial verbs, homographs, contractions,
   dates/ordinals, and FA-EN code-switched tech terms).

Output JSONL schema:
    {"surface": "...", "phoneme": "...", "source": "..."}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

from nimruz_tts.g2p_negara import (
    DEFAULT_NEGARA_DIR,
    NegaraG2P,
    aligned_words,
    normalize_mixed_text,
    split_preserving_segments,
    suspect,
)

# High-value Iranian Persian gold pairs (upsampled during G2P-v2 fine-tuning so
# the 32 MB ByT5 model internalizes spoken Tehran Persian & homographs cleanly).
GOLD_PAIRS: List[Tuple[str, str]] = [
    ("فکر کنم ده دقیقه دیر برسم", "fekr konam dah daqiqe dir beresam"),
    ("فردا ساعت ده و نیم صبح جلسه داریم", "fardA sAate dah o nim sobh jalase dArim"),
    ("ده درصد تخفیف دارد", "dah darsad taxfif dArad"),
    ("این ده کوچک در دامنه کوه است", "in deh kuCak dar dAmaneye kuh ast"),
    ("حس می‌کنم واقعاً شبیه خودمه", "hes mikonam vAqean Sabihe xodame"),
    ("حس خوبی به این پروژه دارم", "hesse xubi be in proje dAram"),
    ("شاید سرش شلوغ بوده", "SAyad sareS Soluq bude"),
    ("معماری سنتی ایران", "memAriye sonnatiye irAn"),
    ("موسیقی سنتی ایرانی", "musiqiye sonnatiye irAni"),
    ("آفت‌ها را از بین برد", "AfathA rA az beyn bord"),
    ("دور میدان شلوغ بود", "dowre meydAn Soluq bud"),
    ("دوباره دور هم جمع شدیم", "dobAre dowre ham jam Sodim"),
    ("خانه ما از مرکز شهر خیلی دور نیست", "xAneye mA az markaze Sahr xeyli dur nist"),
    ("فوق‌العاده‌ست", "foqolAdest"),
    ("خیلی خوشمزه‌ست", "xeyli xoSmazest"),
    ("روی دکمه ذخیره بزن", "ruye dokmeye zaxire bezan"),
    ("تاریخ بیست و ششم آذر", "tArixe bist o SeSome Azar"),
    ("شانزدهم دسامبر دو هزار و بیست و شش", "SAnzdahome desAmbre do hezAr o bist o SeS"),
    ("هی صدام رو می‌شنوی", "hey sedAm ro miSenavi"),
    ("وای سریع بیا ببین چی شده", "vAy sari biyA bebin Ci Sode"),
    ("در گرمای تابستان", "dar garmAye tAbestAn"),
    ("درباره یه موضوع خیلی جذاب", "darbAreye ye mozu xeyli jazzAb"),
    ("من رفتم خونه که کتابم رو بردارم", "man raftam xune ke ketAbam ro bardAram"),
    ("بیا بریم یه قهوه بخوریم", "biyA berim ye qahve bexorim"),
    ("می‌خوایم فردا حرکت کنیم", "mixAym fardA harekat konim"),
    ("دارم بهت می‌گم", "dAram behet migam"),
    ("کره زمین گرد است", "koreye zamin gerd ast"),
    ("کره را روی نان بمال", "kare rA ruye nAn bemAl"),
    ("عدد صفر ممیز دو", "adade sefr momayyez do"),
    ("فردا به سفر می‌رویم", "fardA be safar miravim"),
    ("نه درصد باقی مانده", "noh darsad bAqi mAnde"),
    ("نه من نبودم", "na man nabudam"),
    ("مدل پشمک یک", "modele paSmak yek"),
    ("تیم هوش مصنوعی نیمروز", "time huSe masnuiye nimruz"),
]


def extract_persian_clauses(manifests: List[Path], max_clauses: int, seed: int) -> List[str]:
    seen = set()
    clauses: List[str] = []
    for path in sorted(manifests):
        if "replay" in path.name:
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("lang", "fa") != "fa":
                    continue
                norm = normalize_mixed_text(row["text"])
                for kind, val in split_preserving_segments(norm):
                    if kind != "persian":
                        continue
                    words = aligned_words(val)
                    if not (2 <= len(words) <= 20):
                        continue
                    if val not in seen:
                        seen.add(val)
                        clauses.append(val)
    rng = random.Random(seed)
    rng.shuffle(clauses)
    return clauses[:max_clauses] if max_clauses > 0 else clauses


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSONL train/val dataset for Nimruz G2P-v2")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dir containing manifest_*.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for train.jsonl / val.jsonl")
    parser.add_argument("--negara-dir", type=Path, default=DEFAULT_NEGARA_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-clauses", type=int, default=25000)
    parser.add_argument("--gold-repeat", type=int, default=20)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifests = sorted(args.data_dir.glob("manifest_*.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"No manifest_*.jsonl found in {args.data_dir}")

    clauses = extract_persian_clauses(manifests, args.max_clauses, args.seed)
    g2p = NegaraG2P(checkpoint_dir=args.negara_dir, device=args.device, num_beams=1)
    phones = g2p.phonemize_persian_spans(clauses, batch_size=args.batch_size)

    mined: List[Dict[str, str]] = []
    dropped = 0
    for surf, ph in zip(clauses, phones):
        if suspect(surf, ph):
            dropped += 1
            continue
        mined.append({"surface": surf, "phoneme": ph, "source": "r5_mined"})

    rng = random.Random(args.seed)
    rng.shuffle(mined)
    n_val = max(1, int(len(mined) * args.val_ratio))
    val_rows = mined[:n_val]
    train_rows = mined[n_val:]

    # Upsample gold Iranian Persian pairs into training set (and keep 1x in val for tracking)
    for surf, ph in GOLD_PAIRS:
        for _ in range(args.gold_repeat):
            train_rows.append({"surface": surf, "phoneme": ph, "source": "nimruz_gold"})
    rng.shuffle(train_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    (args.out_dir / "val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_rows),
        encoding="utf-8",
    )
    print(
        f"Built Nimruz G2P-v2 dataset in {args.out_dir}: "
        f"train={len(train_rows)} (gold_x{args.gold_repeat}), val={len(val_rows)}, dropped_suspect={dropped}",
        flush=True,
    )


if __name__ == "__main__":
    main()
