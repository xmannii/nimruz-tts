"""Train the 32,866-parameter shared-encoder Persian Ezafe classifier for Nimruz G2P-v4.

Freezes `weights/nimruz-g2p-v3` (ByT5 encoder, d_model=512) and trains ONLY a 2-layer
MLP (`1024 -> 32 -> 2`, ~128 KiB FP32) on pooled `(word_i, word_{i+1})` encoder states.

Strict zero-leakage & anti-shortcut discipline:
  - Excludes ALL sentences from `eval/g2p_v4_blind_test.jsonl`, `eval/prompts_fa*.jsonl`,
    `eval/g2p_checks.tsv`, and `outputs/g2p_v3_data/val*.jsonl`.
  - Splits `outputs/g2p_v4_authored/persian_full.jsonl` 80/20 strictly by `family`.
  - Caps real-corpus negatives before `را`/`رو` at <= 15% so the classifier cannot cheat.
  - Masks explicit written Ezafe (`ٔ` / `ِ` / `ه‌ی`) in corpus positives before encoding so
    the classifier must predict Ezafe from surrounding sentence syntax.
  - Selects epoch and confidence abstention threshold strictly on the held-out dev split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn

torch.backends.mkldnn.enabled = False

from nimruz_tts.ezafe_head import (
    EzafeClassifier,
    ezafe_candidates,
    pool_boundary_features,
    word_byte_spans,
)
from nimruz_tts.g2p_negara import NegaraG2P, aligned_words

ROOT = Path(__file__).resolve().parent.parent


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(str.maketrans("كي", "کی"))
    return "".join(ch for ch in s.casefold() if ch.isalnum())


def load_forbidden_keys() -> set[str]:
    keys: set[str] = set()
    files = [
        ROOT / "eval" / "g2p_v4_blind_test.jsonl",
        *sorted((ROOT / "eval").glob("prompts_fa*.jsonl")),
        ROOT / "outputs" / "g2p_v3_data" / "val.jsonl",
        ROOT / "outputs" / "g2p_v3_data" / "val_gold.jsonl",
    ]
    for p in files:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("surface", "sentence", "text"):
                if r.get(k):
                    keys.add(norm_key(str(r[k])))
    checks = ROOT / "eval" / "g2p_checks.tsv"
    if checks.exists():
        for line in checks.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) >= 2:
                    keys.add(norm_key(parts[1]))
    return keys


def mask_written_ezafe(word: str) -> Tuple[str, bool]:
    """Strip explicit written Ezafe marks so the encoder must use context."""
    if word.endswith("ه‌ی") and len(word) > 3:
        return word[:-2], True
    if word.endswith("ٔ") and len(word) > 2:
        return word[:-1], True
    if word.endswith("ِ") and len(word) > 2:
        return word[:-1], True
    return word, False


def extract_boundaries_from_gold(
    rows: Sequence[Dict[str, object]],
    focus_weight: float = 6.0,
    context_weight: float = 2.0,
) -> List[Dict[str, object]]:
    """Extract all labeled candidate word boundaries from gold word-aligned Persian rows."""
    examples: List[Dict[str, object]] = []
    for row in rows:
        sent = str(row["surface"])
        phones = str(row["phoneme"]).split()
        spans = word_byte_spans(sent)
        if len(spans) != len(phones) or len(spans) < 2:
            continue
        focus = row.get("focus") or {}
        focus_idx = focus.get("word_index") if row["task"] == "ezafe" else None
        for i in range(len(spans) - 1):
            w = spans[i][0]
            ph = phones[i]
            cand = ezafe_candidates(w, ph)
            if cand is None:
                continue
            _, _, has_ez = cand
            is_focus = focus_idx is not None and i == int(focus_idx)
            examples.append({
                "text": sent,
                "word_index": i,
                "word": w,
                "next_word": spans[i + 1][0],
                "label": 1 if has_ez else 0,
                "weight": focus_weight if is_focus else context_weight,
                "is_focus": is_focus,
                "source": f"authored_{row['task']}",
            })
    return examples


def extract_boundaries_from_corpus(
    train_jsonl: Path,
    forbidden: set[str],
    max_pos: int = 1800,
    max_neg: int = 1800,
    max_ra_neg_share: float = 0.12,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Mine diverse, shortcut-free Persian Ezafe boundaries from v3's real corpus train split."""
    if not train_jsonl.exists():
        return []
    rng = random.Random(seed)
    lines = train_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(lines)

    pos_masked: List[Dict[str, object]] = []
    pos_plain: List[Dict[str, object]] = []
    neg_non_ra: List[Dict[str, object]] = []
    neg_ra: List[Dict[str, object]] = []
    seen_sent = set()

    for line in lines:
        if len(pos_masked) + len(pos_plain) >= max_pos * 2 and len(neg_non_ra) >= max_neg:
            break
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("source", "")).startswith("gold"):
            continue
        raw = str(r.get("surface") or "").strip()
        target = str(r.get("phoneme") or r.get("target") or "").strip()
        if not raw or not target or re.search(r"[A-Za-z0-9۰-۹]", raw):
            continue
        k = norm_key(raw)
        if k in forbidden or k in seen_sent:
            continue
        seen_sent.add(k)

        raw_words = aligned_words(raw)
        phones = target.split()
        if len(raw_words) != len(phones) or len(raw_words) < 3 or len(raw_words) > 22:
            continue

        # Mask any explicit written Ezafe marks in the sentence before feeding to encoder
        masked_words: List[str] = []
        was_marked: List[bool] = []
        for w in raw_words:
            mw, flag = mask_written_ezafe(w)
            masked_words.append(mw)
            was_marked.append(flag)
        masked_sent = " ".join(masked_words)
        spans = word_byte_spans(masked_sent)
        if len(spans) != len(phones):
            continue

        for i in range(len(spans) - 1):
            w = spans[i][0]
            nxt = spans[i + 1][0]
            ph = phones[i]
            cand = ezafe_candidates(w, ph)
            if cand is None:
                continue
            _, _, has_ez = cand
            ex = {
                "text": masked_sent,
                "word_index": i,
                "word": w,
                "next_word": nxt,
                "label": 1 if has_ez else 0,
                "weight": 1.5 if (has_ez and was_marked[i]) else 1.0,
                "is_focus": False,
                "source": "corpus_masked_pos" if (has_ez and was_marked[i]) else "corpus",
            }
            if has_ez:
                if was_marked[i]:
                    if len(pos_masked) < max_pos:
                        pos_masked.append(ex)
                elif len(pos_plain) < max_pos:
                    pos_plain.append(ex)
            else:
                if nxt in {"را", "رو"}:
                    neg_ra.append(ex)
                elif len(neg_non_ra) < max_neg:
                    neg_non_ra.append(ex)

    # Combine: prioritize masked written-Ezafe positives + diverse plain positives
    n_pos_masked = min(len(pos_masked), max_pos // 2)
    n_pos_plain = min(len(pos_plain), max_pos - n_pos_masked)
    chosen_pos = pos_masked[:n_pos_masked] + pos_plain[:n_pos_plain]

    # Strictly cap `را`/`رو` negatives at <= max_ra_neg_share so zero shortcut is possible
    n_neg_target = min(max_neg, len(chosen_pos))
    n_ra = min(len(neg_ra), int(n_neg_target * max_ra_neg_share))
    n_non_ra = min(len(neg_non_ra), n_neg_target - n_ra)
    chosen_neg = neg_non_ra[:n_non_ra] + neg_ra[:n_ra]
    return chosen_pos + chosen_neg


@torch.inference_mode()
def encode_examples(
    g2p: NegaraG2P,
    examples: Sequence[Dict[str, object]],
    window_size: int = 4,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute frozen ByT5 encoder boundary features once for all examples."""
    unique_texts = list(dict.fromkeys(str(ex["text"]) for ex in examples))
    text_to_indices: Dict[str, List[int]] = {}
    for ex in examples:
        t = str(ex["text"])
        text_to_indices.setdefault(t, []).append(int(ex["word_index"]))

    feat_cache: Dict[Tuple[str, int], torch.Tensor] = {}
    encoder = g2p.model.get_encoder()
    ordered = sorted(unique_texts, key=lambda s: len(s.encode("utf-8")))

    for start in range(0, len(ordered), batch_size):
        batch_texts = ordered[start : start + batch_size]
        encoded = g2p.tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(g2p.device)
        out = encoder(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            return_dict=True,
        )
        hidden = out.last_hidden_state.cpu()
        for row_i, text in enumerate(batch_texts):
            spans = word_byte_spans(text)
            idxs = sorted(set(text_to_indices[text]))
            pooled = pool_boundary_features(hidden[row_i], spans, idxs, window_size=window_size)
            for idx, vec in zip(idxs, pooled):
                feat_cache[(text, idx)] = vec

    xs = torch.stack([feat_cache[(str(ex["text"]), int(ex["word_index"]))] for ex in examples], dim=0)
    ys = torch.tensor([int(ex["label"]) for ex in examples], dtype=torch.long)
    ws = torch.tensor([float(ex["weight"]) for ex in examples], dtype=torch.float32)
    return xs, ys, ws


def score_predictions(
    probs: torch.Tensor,
    ys: torch.Tensor,
    v3_preds: Sequence[int],
    thr: float,
) -> Dict[str, float]:
    lo = 1.0 - thr
    tp = fp = tn = fn = fixed = broken = abstained = 0
    for p, y, v3 in zip(probs.tolist(), ys.tolist(), v3_preds):
        if p >= thr:
            pred = 1
        elif p <= lo:
            pred = 0
        else:
            pred = v3
            abstained += 1
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1
        if v3 != y and pred == y:
            fixed += 1
        elif v3 == y and pred != y:
            broken += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, len(ys))
    return {
        "thr": thr,
        "acc": round(acc, 4),
        "prec": round(prec, 4),
        "rec": round(rec, 4),
        "f1": round(f1, 4),
        "fixed": fixed,
        "broken": broken,
        "net_gain": fixed - broken,
        "abstained": abstained,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "weights" / "nimruz-g2p-v3")
    parser.add_argument("--authored", type=Path, default=ROOT / "outputs" / "g2p_v4_authored" / "persian_full.jsonl")
    parser.add_argument("--corpus-train", type=Path, default=ROOT / "outputs" / "g2p_v3_data" / "train.jsonl")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "nimruz-g2p-v4-ezafe")
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--window-size", type=int, default=4, choices=[2, 4])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus-per-class", type=int, default=3500)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    forbidden = load_forbidden_keys()
    authored_rows = [json.loads(l) for l in args.authored.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strict family-grouped 80/20 split on authored Persian sentences (stratified by task)
    by_task_fam: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    for r in authored_rows:
        by_task_fam.setdefault(str(r["task"]), {}).setdefault(str(r["family"]), []).append(r)

    train_authored_rows: List[Dict[str, object]] = []
    dev_authored_rows: List[Dict[str, object]] = []
    rng = random.Random(args.seed)
    for task, fam_map in sorted(by_task_fam.items()):
        fams = sorted(fam_map.keys())
        rng.shuffle(fams)
        n_dev = max(2, round(len(fams) * 0.20))
        dev_fams = set(fams[:n_dev])
        for f, grp in fam_map.items():
            if f in dev_fams:
                dev_authored_rows.extend(grp)
            else:
                train_authored_rows.extend(grp)

    # Also add all dev_authored sentences to forbidden so corpus mining can never leak dev
    for r in dev_authored_rows:
        forbidden.add(norm_key(str(r["surface"])))

    # Include the 302 hand-verified v2/v3 gold train sentences (strictly disjoint from val_gold & blind_test)
    from data.g2p_v2_gold import GOLD_TRAIN_PAIRS
    v2_gold_rows: List[Dict[str, object]] = []
    for cat, surf, ph in GOLD_TRAIN_PAIRS:
        if norm_key(surf) in forbidden or re.search(r"[A-Za-z0-9۰-۹]", surf):
            continue
        v2_gold_rows.append({"surface": surf, "phoneme": ph, "task": f"v2_{cat}", "focus": {}})
    train_v2_gold = extract_boundaries_from_gold(v2_gold_rows, focus_weight=2.5, context_weight=2.5)

    train_gold = extract_boundaries_from_gold(train_authored_rows, focus_weight=8.0, context_weight=2.5) + train_v2_gold
    dev_gold = extract_boundaries_from_gold(dev_authored_rows, focus_weight=1.0, context_weight=1.0)
    dev_focus = [ex for ex in dev_gold if ex["is_focus"]]

    corpus_ex = extract_boundaries_from_corpus(
        args.corpus_train,
        forbidden=forbidden,
        max_pos=args.corpus_per_class,
        max_neg=args.corpus_per_class,
        max_ra_neg_share=0.12,
        seed=args.seed,
    )
    train_all = train_gold + corpus_ex

    print(
        f"Prepared boundaries | train_gold={len(train_gold)} (pos={sum(e['label'] for e in train_gold)}, "
        f"v2_gold={len(train_v2_gold)}) | corpus={len(corpus_ex)} (pos={sum(e['label'] for e in corpus_ex)}, "
        f"ra_neg={sum(1 for e in corpus_ex if e['label']==0 and e['next_word'] in {'را','رو'})}) "
        f"| dev_all={len(dev_gold)} | dev_ezafe_focus={len(dev_focus)}"
    )

    g2p = NegaraG2P(checkpoint_dir=args.model_dir, device="cpu", num_beams=1, ezafe_mode="off")

    # Get baseline v3 predictions on dev so threshold selection measures real fixed vs broken
    dev_unique = list(dict.fromkeys(str(ex["text"]) for ex in dev_gold))
    dev_v3_map = dict(zip(dev_unique, g2p.phonemize_persian_spans(dev_unique, batch_size=32)))
    dev_v3_labels: List[int] = []
    for ex in dev_gold:
        toks = dev_v3_map[str(ex["text"])].split()
        idx = int(ex["word_index"])
        cand = ezafe_candidates(str(ex["word"]), toks[idx]) if idx < len(toks) else None
        dev_v3_labels.append(1 if (cand is not None and cand[2]) else 0)

    print(f"Extracting frozen ByT5 encoder features (window_size={args.window_size})...")
    X_train, y_train, w_train = encode_examples(g2p, train_all, window_size=args.window_size, batch_size=32)
    X_dev, y_dev, _ = encode_examples(g2p, dev_gold, window_size=args.window_size, batch_size=32)
    focus_mask = [bool(ex["is_focus"]) for ex in dev_gold]

    head = EzafeClassifier(
        d_model=X_train.shape[1] // args.window_size,
        hidden_dim=args.hidden_dim,
        dropout=0.30,
        window_size=args.window_size,
    )
    print(f"EzafeClassifier params: {head.count_params():,} ({head.count_params() * 4 / 1024:.1f} KiB FP32)")

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.10)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    crit = nn.CrossEntropyLoss(reduction="none", label_smoothing=0.10)

    best_score = -1.0
    best_state = None
    best_epoch = 0

    n_train = X_train.shape[0]
    bs = 128
    for ep in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        for s in range(0, n_train, bs):
            idx = perm[s : s + bs]
            logits = head(X_train[idx])
            loss = (crit(logits, y_train[idx]) * w_train[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()

        head.eval()
        with torch.inference_mode():
            dev_probs = torch.softmax(head(X_dev), dim=-1)[:, 1]
        m_all = score_predictions(dev_probs, y_dev, dev_v3_labels, thr=0.50)
        f_probs = dev_probs[focus_mask]
        f_y = y_dev[focus_mask]
        f_v3 = [v for v, m in zip(dev_v3_labels, focus_mask) if m]
        m_foc = score_predictions(f_probs, f_y, f_v3, thr=0.50)
        # Joint selection metric: dev focus F1 + dev all-boundary net-gain accuracy
        score = 0.55 * m_foc["f1"] + 0.45 * m_all["f1"]
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if ep in (1, 10, 20, 30, args.epochs):
            print(
                f"  ep {ep:2d}/{args.epochs} | loss={ep_loss/n_train:.4f} | "
                f"dev_all F1={m_all['f1']:.3f} (+{m_all['fixed']}/-{m_all['broken']}) | "
                f"dev_focus F1={m_foc['f1']:.3f} (+{m_foc['fixed']}/-{m_foc['broken']})"
            )

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()

    # Sweep abstention threshold strictly on dev
    with torch.inference_mode():
        dev_probs = torch.softmax(head(X_dev), dim=-1)[:, 1]
    f_probs = dev_probs[focus_mask]
    f_y = y_dev[focus_mask]
    f_v3 = [v for v, m in zip(dev_v3_labels, focus_mask) if m]

    print("\nDev threshold calibration (fixed vs broken relative to v3):")
    best_thr = 0.60
    best_thr_obj = -1e9
    sweep = []
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        ma = score_predictions(dev_probs, y_dev, dev_v3_labels, thr=thr)
        mf = score_predictions(f_probs, f_y, f_v3, thr=thr)
        # Penalize regressions 3x so we strongly protect already-correct v3 readings
        obj = (mf["fixed"] - 3.0 * mf["broken"]) + 0.5 * (ma["fixed"] - 3.0 * ma["broken"])
        sweep.append({"thr": thr, "dev_all": ma, "dev_focus": mf, "obj": round(obj, 2)})
        print(
            f"  thr={thr:.2f} | dev_all: F1={ma['f1']:.3f} (+{ma['fixed']}/-{ma['broken']}, abs={ma['abstained']}) "
            f"| dev_focus: F1={mf['f1']:.3f} (+{mf['fixed']}/-{mf['broken']}, abs={mf['abstained']}) | obj={obj:.2f}"
        )
        if obj > best_thr_obj:
            best_thr_obj = obj
            best_thr = thr

    out_path = args.out_dir / "ezafe_head.pt"
    meta = {
        "base_model": str(args.model_dir.name),
        "window_size": args.window_size,
        "params": head.count_params(),
        "best_epoch": best_epoch,
        "recommended_threshold": best_thr,
        "train_gold_boundaries": len(train_gold),
        "train_corpus_boundaries": len(corpus_ex),
        "dev_all_boundaries": len(dev_gold),
        "dev_focus_boundaries": len(dev_focus),
        "dev_sweep": sweep,
    }
    head.save(out_path, metadata=meta)
    (args.out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} (best_epoch={best_epoch}, recommended_thr={best_thr:.2f})")


if __name__ == "__main__":
    main()
