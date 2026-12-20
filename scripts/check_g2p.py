"""Evaluate targeted pronunciation checks, optionally auditing local manifests."""
import argparse
import csv
import re
import random
from pathlib import Path

from data.phonemize_manifests import collect_persian_rows
from nimruz_tts.g2p_negara import NegaraG2P, normalize_mixed_text, surface_words


def cases():
    path = Path(__file__).resolve().parents[1] / "eval/g2p_checks.tsv"
    with path.open(encoding="utf8") as f:
        return [row for row in csv.reader(f, delimiter="\t") if row and not row[0].startswith("#")]


def matches(expected, phones):
    return bool(re.search(r"(?<![A-Za-z])" + re.escape(expected) + r"(?![A-Za-z])", phones))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--per-source", type=int, default=120)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("outputs/g2p_review.tsv"))
    args = ap.parse_args()
    g = NegaraG2P(device=args.device)
    rows = cases()
    if args.data_dir:
        groups = {}
        for cid, text in collect_persian_rows(args.data_dir):
            groups.setdefault(cid.split(":")[0], []).append(text)
        for source, texts in groups.items():
            sample = random.Random(1931).sample(texts, min(len(texts), args.per_source))
            rows.extend((source, t, "") for t in sample)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    hits = checks = flagged = 0
    with args.out.open("w", encoding="utf8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(("group", "text", "expected", "phones", "status"))
        for start in range(0, len(rows), 512):
            batch = rows[start:start+512]
            predictions = g.convert_batch([r[1] for r in batch])
            for (group, text, expected), phones in zip(batch, predictions, strict=True):
                if expected:
                    checks += 1
                    good = matches(expected, phones)
                    hits += good
                    status = "pass" if good else "miss"
                else:
                    delta = len(phones.split()) - len(surface_words(normalize_mixed_text(text)))
                    status = "inspect" if abs(delta) > 1 else "unscored"
                    flagged += status == "inspect"
                writer.writerow((group, text, expected, phones, status))
    print(f"{hits}/{checks} targeted checks. {flagged} unlabelled length outliers. Review {args.out}")


if __name__ == "__main__":
    main()
