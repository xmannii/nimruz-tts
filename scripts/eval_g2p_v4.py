"""Benchmark Nimruz G2P variants on the frozen blind test and/or authored dev set.

Measures:
  - Ezafe same-next-word contrast accuracy, precision, recall, F1, pair exact match
  - Mixed-script glued suffix exact match & glued-token rate
  - Structured normalization exact value match across all 15 types (text + phoneme)
  - Homograph & spoken Persian focus-word accuracy & sentence PER
  - Warm per-sentence p50 / p95 latency on CPU
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

torch.backends.mkldnn.enabled = False

from nimruz_tts.g2p_negara import NegaraG2P, aligned_words, normalize_mixed_text
from nimruz_tts.textnorm import HARAKAT

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BLIND = ROOT / "eval" / "g2p_v4_blind_test.jsonl"
DEFAULT_MODEL = ROOT / "weights" / "nimruz-g2p-v3"


def strip_harakat(s: str) -> str:
    for ch in HARAKAT + "\u0654":
        s = s.replace(ch, "")
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def extract_focus_phone(surface: str, pred_phones: str, word_index: int) -> Optional[str]:
    words = aligned_words(surface)
    toks = pred_phones.split()
    if len(words) == len(toks) and 0 <= word_index < len(toks):
        return toks[word_index]
    return None


def norm_fa_to_expected_phones(g2p: NegaraG2P, spoken_fa: str) -> str:
    # Deterministic expected Negara phonemes for GPU / version spans
    word_map = {
        "آر": "Ar", "تی": "ti", "ایکس": "iks", "وی": "vi", "نقطه": "noqte",
        "صفر": "sefr", "یک": "yek", "دو": "do", "سه": "se", "چهار": "CahAr",
        "پنج": "panj", "شش": "SeS", "هفت": "haft", "هشت": "haSt", "نه": "noh",
        "ده": "dah", "یازده": "yAzdah", "دوازده": "davAzdah", "سیزده": "sizdah",
        "چهارده": "CahArdah", "پانزده": "pAnzdah", "شانزده": "SAnzdah",
        "هفده": "hefdah", "هجده": "hejdah", "نوزده": "nuzdah",
        "بیست": "bist", "سی": "si", "چهل": "Cehel", "پنجاه": "panjAh",
        "شصت": "Sast", "هفتاد": "haftAd", "هشتاد": "haStAd", "نود": "navad",
        "و": "o",
    }
    toks = spoken_fa.split()
    if all(t in word_map for t in toks):
        return " ".join(word_map[t] for t in toks)
    return g2p.convert(spoken_fa, normalize=True, phonemize_latin=True)


def evaluate(
    g2p: NegaraG2P,
    dataset_path: Path,
    tag: str,
    measure_latency: bool = True,
    out_json: Optional[Path] = None,
) -> Dict[str, object]:
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [str(r.get("sentence") or r["surface"]) for r in rows]

    t0 = time.perf_counter()
    preds = g2p.convert_batch(texts, normalize=True, batch_size=32, phonemize_latin=True)
    batch_s = time.perf_counter() - t0

    # 1. Ezafe contrasts
    ez_tp = ez_fp = ez_tn = ez_fn = ez_unaligned = 0
    ez_exact_sent = 0
    ez_total = 0
    ez_per_num = ez_per_den = 0
    pair_ok: Dict[object, List[bool]] = defaultdict(list)
    ez_errors: List[Dict[str, object]] = []

    # 2. Mixed suffixes
    mix_total = mix_exact = mix_glued = 0
    mix_errors: List[Dict[str, object]] = []

    # 3. Structured normalization
    norm_by_cat: Dict[str, List[bool]] = defaultdict(list)
    norm_errors: List[Dict[str, object]] = []

    # 4. Homographs & spoken
    hs_counts: Dict[str, List[bool]] = defaultdict(list)
    hs_errors: List[Dict[str, object]] = []

    for row, sent, pred in zip(rows, texts, preds):
        task = row["task"]
        focus = row["focus"]
        if task == "ezafe":
            ez_total += 1
            ref_sent = row["phoneme"]
            if pred == ref_sent:
                ez_exact_sent += 1
            ez_per_num += edit_distance(ref_sent.replace(" ", ""), pred.replace(" ", ""))
            ez_per_den += len(ref_sent.replace(" ", ""))
            pred_tok = extract_focus_phone(sent, pred, int(focus["word_index"]))
            ref_tok = str(focus["phones"])
            gold_has_ez = focus["ezafe"] != "none"
            if pred_tok is None:
                ez_unaligned += 1
                ok = False
            else:
                # Determine whether predicted token added Ezafe relative to base form
                base_tok = ref_tok[: -len(str(focus["ezafe"]))] if gold_has_ez else ref_tok
                pred_has_ez = pred_tok in (base_tok + "e", base_tok + "ye")
                if gold_has_ez and pred_has_ez:
                    ez_tp += 1
                elif not gold_has_ez and not pred_has_ez and pred_tok == base_tok:
                    ez_tn += 1
                elif not gold_has_ez and pred_has_ez:
                    ez_fp += 1
                elif gold_has_ez and not pred_has_ez:
                    ez_fn += 1
                else:
                    # Neither exact base nor base+ezafe (stem vowel/consonant diff)
                    if gold_has_ez:
                        ez_fn += 1
                    else:
                        ez_fp += 1
                ok = pred_tok == ref_tok
            pair_ok[row.get("pair_id", row["family"])].append(ok)
            if not ok:
                ez_errors.append({
                    "id": row["id"], "surface": sent, "target": focus["text"],
                    "ref": ref_tok, "pred": pred_tok, "gold_ezafe": focus["ezafe"],
                    "pred_full": pred,
                })

        elif task == "mixed_suffix":
            mix_total += 1
            ref_tok = str(focus["phones"])
            pred_toks = [re.sub(r"[,.!?;:؟،]+$", "", t) for t in pred.split()]
            exact = ref_tok in pred_toks
            # Also check glued (suffix attached without space even if stem vowel differs slightly)
            suf_map = {"های": "hAye", "ها": "hA", "هاش": "hAS", "هام": "hAm", "مون": "mun", "تون": "tun", "م": "m"}
            suf_tail = suf_map.get(str(focus.get("suffix", "")), "")
            glued = exact or (bool(suf_tail) and any(t.endswith(suf_tail) and len(t) > len(suf_tail) + 1 for t in pred_toks))
            if exact:
                mix_exact += 1
            if glued:
                mix_glued += 1
            if not exact:
                mix_errors.append({
                    "id": row["id"], "sentence": sent, "target": focus["text"],
                    "ref": ref_tok, "pred": pred, "glued": glued,
                })

        elif task.startswith("norm_"):
            cat = task.removeprefix("norm_")
            norm_txt = strip_harakat(normalize_mixed_text(sent))
            expected_fa = strip_harakat(str(focus["spoken_fa"]))
            has_raw_digits = bool(re.search(r"[0-9۰-۹]", pred))
            if cat in {"gpu", "version"}:
                exp_ph = norm_fa_to_expected_phones(g2p, expected_fa)
                ok = (exp_ph in pred) and not has_raw_digits
                detail = {"exp_ph": exp_ph, "pred": pred, "norm": norm_txt}
            else:
                exp_full = strip_harakat(str(row["normalized"]))
                ok = (norm_txt == exp_full) and not has_raw_digits
                detail = {"exp_norm": exp_full, "norm": norm_txt, "pred": pred}
            norm_by_cat[cat].append(ok)
            if not ok:
                norm_errors.append({"id": row["id"], "cat": cat, "sentence": sent, "target": focus["text"], **detail})

        elif task in {"homograph", "homographs", "spoken", "narration"}:
            pred_tok = extract_focus_phone(sent, pred, int(focus["word_index"]))
            ref_tok = str(focus["phones"])
            ok = pred_tok == ref_tok
            hs_counts[task].append(ok)
            if not ok:
                hs_errors.append({
                    "id": row["id"], "task": task, "surface": sent, "target": focus["text"],
                    "ref": ref_tok, "pred": pred_tok, "pred_full": pred,
                })

    # Compute latency (warm single-sentence p50 / p95 on first 30 diverse sentences)
    lat_stats: Dict[str, float] = {}
    if measure_latency:
        sample_sents = texts[:30]
        _ = g2p.convert(sample_sents[0], normalize=True, phonemize_latin=True)  # warmup
        times_ms = []
        for s in sample_sents:
            ts = time.perf_counter()
            _ = g2p.convert(s, normalize=True, phonemize_latin=True)
            times_ms.append((time.perf_counter() - ts) * 1000.0)
        times_ms.sort()
        lat_stats = {
            "n": len(times_ms),
            "p50_ms": round(times_ms[len(times_ms) // 2], 2),
            "p95_ms": round(times_ms[int(len(times_ms) * 0.95)], 2),
            "mean_ms": round(sum(times_ms) / len(times_ms), 2),
        }

    ez_prec = ez_tp / max(1, ez_tp + ez_fp)
    ez_rec = ez_tp / max(1, ez_tp + ez_fn)
    ez_f1 = 2 * ez_prec * ez_rec / max(1e-9, ez_prec + ez_rec)
    ez_acc = (ez_tp + ez_tn) / max(1, ez_total)
    ez_pairs_passed = sum(1 for v in pair_ok.values() if len(v) == 2 and all(v))
    ez_pairs_total = sum(1 for v in pair_ok.values() if len(v) == 2)

    norm_total = sum(len(v) for v in norm_by_cat.values())
    norm_pass = sum(sum(v) for v in norm_by_cat.values())

    report = {
        "tag": tag,
        "dataset": str(dataset_path.resolve().relative_to(ROOT)),
        "total_rows": len(rows),
        "batch_wall_s": round(batch_s, 3),
        "latency": lat_stats,
        "ezafe": {
            "total": ez_total,
            "focus_acc": round(ez_acc, 4),
            "precision": round(ez_prec, 4),
            "recall": round(ez_rec, 4),
            "f1": round(ez_f1, 4),
            "tp": ez_tp, "fp": ez_fp, "tn": ez_tn, "fn": ez_fn, "unaligned": ez_unaligned,
            "pair_exact": f"{ez_pairs_passed}/{ez_pairs_total}",
            "pair_exact_rate": round(ez_pairs_passed / max(1, ez_pairs_total), 4),
            "sent_exact_rate": round(ez_exact_sent / max(1, ez_total), 4),
            "per": round(ez_per_num / max(1, ez_per_den), 4),
            "errors": ez_errors,
        },
        "mixed_suffix": {
            "total": mix_total,
            "exact": mix_exact,
            "exact_rate": round(mix_exact / max(1, mix_total), 4),
            "glued": mix_glued,
            "glued_rate": round(mix_glued / max(1, mix_total), 4),
            "errors": mix_errors,
        },
        "structured_norm": {
            "total": norm_total,
            "pass": norm_pass,
            "pass_rate": round(norm_pass / max(1, norm_total), 4),
            "by_cat": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(norm_by_cat.items())},
            "errors": norm_errors,
        },
        "homograph_spoken": {
            k: {"pass": sum(v), "total": len(v), "rate": round(sum(v) / max(1, len(v)), 4)}
            for k, v in sorted(hs_counts.items())
        },
        "homograph_spoken_errors": hs_errors,
    }

    print(f"=== {tag} on {dataset_path.name} ({len(rows)} rows, {batch_s:.2f}s) ===")
    if ez_total:
        print(
            f"  Ezafe ({ez_total}): acc={ez_acc:.1%} | P={ez_prec:.1%} R={ez_rec:.1%} F1={ez_f1:.1%} "
            f"(TP={ez_tp} FP={ez_fp} TN={ez_tn} FN={ez_fn}) | pair_exact={ez_pairs_passed}/{ez_pairs_total} "
            f"({ez_pairs_passed/max(1,ez_pairs_total):.1%}) | PER={report['ezafe']['per']:.2%}"
        )
    if mix_total:
        print(
            f"  Mixed suffix ({mix_total}): exact={mix_exact}/{mix_total} ({mix_exact/mix_total:.1%}) "
            f"| glued={mix_glued}/{mix_total} ({mix_glued/mix_total:.1%})"
        )
    if norm_total:
        print(f"  Structured norm ({norm_total}): pass={norm_pass}/{norm_total} ({norm_pass/norm_total:.1%})")
        print("   ", " ".join(f"{k}:{v}" for k, v in report["structured_norm"]["by_cat"].items()))
    for k, d in report["homograph_spoken"].items():
        print(f"  {k} ({d['total']}): {d['pass']}/{d['total']} ({d['rate']:.1%})")
    if lat_stats:
        print(f"  Warm latency (n={lat_stats['n']}): p50={lat_stats['p50_ms']}ms | p95={lat_stats['p95_ms']}ms")

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--ezafe-head", type=Path, default=None)
    parser.add_argument("--parsbert-dir", type=Path, default=None)
    parser.add_argument("--ezafe-mode", type=str, default="off", choices=["off", "simple_rule", "head", "parsbert"])
    parser.add_argument("--ezafe-threshold", type=float, default=None)
    parser.add_argument("--ezafe-add-threshold", type=float, default=None)
    parser.add_argument("--ezafe-remove-threshold", type=float, default=None)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_BLIND)
    parser.add_argument("--tag", type=str, default="g2p_v3_baseline")
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    kwargs = {
        "checkpoint_dir": args.model_dir,
        "device": "cpu",
        "num_beams": 1,
        "ezafe_mode": args.ezafe_mode,
        "ezafe_threshold": args.ezafe_threshold,
        "ezafe_add_threshold": args.ezafe_add_threshold,
        "ezafe_remove_threshold": args.ezafe_remove_threshold,
    }
    if args.parsbert_dir is not None:
        kwargs["parsbert_dir"] = args.parsbert_dir
        kwargs["ezafe_mode"] = "parsbert"
    elif args.ezafe_head is not None:
        kwargs["ezafe_head_path"] = args.ezafe_head
        if args.ezafe_mode == "off":
            kwargs["ezafe_mode"] = "head"
    g2p = NegaraG2P(**kwargs)
    evaluate(g2p, args.dataset, tag=args.tag, measure_latency=not args.no_latency, out_json=args.out)


if __name__ == "__main__":
    main()
