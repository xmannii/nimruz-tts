"""Train Nimruz G2P-v5 ParsBERT-ZWNJ Ezafe Classifier (Apache-2.0).

Trains `HooshvareLab/bert-fa-zwnj-base` for word-level binary Ezafe tagging (`0=none`, `1=ezafe`)
on:
  1. Clean Tars/DeepSeek-labeled pure-studio sentences (`ezafe_25k.jsonl`)
  2. Authored high-precision minimal-pair Ezafe contrasts (`data/g2p_v4_authored/ezafe.psv`
     plus `spoken.psv`, `narration.psv`, `homographs.psv`, oversampled 4x)

Strict guardrails:
  - Asserts ZERO sentence overlap with frozen `eval/g2p_v4_blind_test.jsonl`.
  - Calibrates optimal probability threshold on held-out validation split for max word-level F1.
  - Copies verified `stem_lexicon_v5.json` into output model dir & saves `g2p_v5_meta.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nimruz_tts.parsbert_ezafe import DEFAULT_PARSBERT_BASE

BLIND_PATH = REPO_ROOT / "eval/g2p_v4_blind_test.jsonl"


def norm_key(words: List[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(words)).strip()


def load_blind_keys() -> Set[str]:
    keys: Set[str] = set()
    if BLIND_PATH.exists():
        for l in BLIND_PATH.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            s = str(r.get("sentence") or r.get("surface") or "")
            s_clean = re.sub(r"[،؛؟.,!?;:«»\"'()]+", " ", s)
            keys.add(norm_key(s_clean.split()))
    return keys


def load_authored_ezafe(authored_dir: Path, repeat: int = 8) -> List[Dict[str, object]]:
    """Parse minimal-pair [target] Ezafe contrasts directly from data/g2p_v4_authored/ezafe.psv."""
    rows: List[Dict[str, object]] = []
    ez_psv = authored_dir / "ezafe.psv"
    if not ez_psv.exists():
        return rows
    for raw in ez_psv.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        for surf, gold_label in ((parts[0], 0), (parts[2], 1)):
            toks = surf.split()
            ws: List[str] = []
            target_idx = -1
            for i, tok in enumerate(toks):
                if tok.startswith("[") and tok.endswith("]"):
                    target_idx = i
                    ws.append(tok[1:-1])
                else:
                    ws.append(re.sub(r"[،؛؟.,!?;:«»\"'()]+", "", tok))
            ws = [w for w in ws if w]
            if target_idx < 0 or target_idx >= len(ws):
                continue
            mask_tags = [-100] * len(ws)
            mask_tags[target_idx] = gold_label
            for _ in range(repeat):
                rows.append({"words": ws, "labels": mask_tags, "source": "authored_contrast"})
    return rows


class WordEzafeDataset(Dataset):
    def __init__(self, rows: List[Dict[str, object]], tokenizer, max_len: int = 192) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        r = self.rows[idx]
        words: List[str] = r["words"]  # type: ignore
        labels: List[int] = r["labels"]  # type: ignore
        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_len,
        )
        w_ids = enc.word_ids()
        aligned: List[int] = []
        seen: Set[int] = set()
        for wid in w_ids:
            if wid is None or wid in seen or wid >= len(labels):
                aligned.append(-100)
            else:
                seen.add(wid)
                aligned.append(int(labels[wid]))
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": aligned,
        }


def make_collate(pad_id: int):
    def collate(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn_mask.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


@torch.inference_mode()
def evaluate_val(model, loader, device: str) -> Tuple[float, float, float, float, float]:
    model.eval()
    all_probs: List[np.ndarray] = []
    all_gold: List[np.ndarray] = []
    tot_loss = 0.0
    n_batches = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        tot_loss += float(out.loss.item())
        n_batches += 1
        probs = torch.softmax(out.logits, dim=-1)[..., 1].detach().cpu().numpy()
        gold = batch["labels"].detach().cpu().numpy()
        mask = gold != -100
        all_probs.append(probs[mask])
        all_gold.append(gold[mask])

    p_arr = np.concatenate(all_probs)
    g_arr = np.concatenate(all_gold)

    best_f1, best_thr, best_p, best_r = -1.0, 0.50, 0.0, 0.0
    for thr in np.linspace(0.30, 0.75, 19):
        pred = (p_arr >= thr).astype(np.int32)
        tp = int(((pred == 1) & (g_arr == 1)).sum())
        fp = int(((pred == 1) & (g_arr == 0)).sum())
        fn = int(((pred == 0) & (g_arr == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best_f1:
            best_f1, best_thr, best_p, best_r = f1, float(thr), prec, rec
    return tot_loss / max(1, n_batches), best_f1, best_p, best_r, best_thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-jsonl", type=Path, required=True, help="Clean ezafe_25k.jsonl from build_g2p_v5_data.py")
    ap.add_argument("--lexicon", type=Path, default=None, help="Optional verified stem_lexicon_v5.json to bundle")
    ap.add_argument("--base-model", default=DEFAULT_PARSBERT_BASE)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--push-to-hub", default=None, help="Private HF repo ID (e.g. xmanii/nimruz-g2p-v5)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training ParsBERT-ZWNJ ({args.base_model}) on {device}", flush=True)

    blind_keys = load_blind_keys()
    raw_rows: List[Dict[str, object]] = []
    leaked = 0
    for l in args.data_jsonl.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        ws = r["words"]
        ez = r["ezafe"]
        if len(ws) != len(ez) or len(ws) < 2:
            continue
        if norm_key(ws) in blind_keys:
            leaked += 1
            continue
        raw_rows.append({"words": ws, "labels": [int(x) for x in ez], "source": r.get("source", "studio")})

    assert leaked == 0, f"Found {leaked} blind test overlaps in {args.data_jsonl}!"
    rng = random.Random(args.seed)
    rng.shuffle(raw_rows)
    n_val = max(200, int(len(raw_rows) * args.val_fraction))
    val_rows = raw_rows[:n_val]
    train_rows = raw_rows[n_val:]

    # Mix in authored minimal-pair focus rows (train split only, zero blind overlap)
    authored_rows = [
        r for r in load_authored_ezafe(REPO_ROOT / "data/g2p_v4_authored", repeat=4)
        if norm_key(r["words"]) not in blind_keys  # type: ignore
    ]
    train_rows.extend(authored_rows)
    rng.shuffle(train_rows)
    print(f"Split: train={len(train_rows)} (incl. {len(authored_rows)} authored focus) | val={len(val_rows)} | blind_overlap=0", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "NO_EZAFE", 1: "EZAFE"},
        label2id={"NO_EZAFE": 0, "EZAFE": 1},
    ).to(device)

    train_ds = WordEzafeDataset(train_rows, tokenizer)
    val_ds = WordEzafeDataset(val_rows, tokenizer)
    collate = make_collate(tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.08 * total_steps), num_training_steps=total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_meta: Dict[str, object] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += float(loss.item())
            if step % 100 == 0 or step == len(train_loader):
                print(f"[ep {epoch}/{args.epochs} step {step:4d}/{len(train_loader)}] train_loss={tr_loss/step:.4f}", flush=True)

        vloss, vf1, vp, vr, vthr = evaluate_val(model, val_loader, device)
        print(f"==> Epoch {epoch} VAL: loss={vloss:.4f} | F1={100*vf1:.2f}% (P={100*vp:.2f}% R={100*vr:.2f}%) @ thr={vthr:.3f}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1
            best_meta = {
                "base_model": args.base_model,
                "best_epoch": epoch,
                "val_loss": round(vloss, 5),
                "val_f1": round(vf1, 5),
                "val_precision": round(vp, 5),
                "val_recall": round(vr, 5),
                "threshold": round(vthr, 3),
                "train_sentences": len(train_rows),
                "val_sentences": len(val_rows),
            }
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            (args.out_dir / "g2p_v5_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")
            print(f"    Saved new best model -> {args.out_dir} (F1={100*vf1:.2f}%)", flush=True)

    if args.lexicon and args.lexicon.exists():
        shutil.copy2(args.lexicon, args.out_dir / "stem_lexicon_v5.json")
        print(f"Bundled verified stem lexicon -> {args.out_dir / 'stem_lexicon_v5.json'}", flush=True)

    print("FINAL BEST:", json.dumps(best_meta, indent=2), flush=True)

    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push_to_hub, repo_type="model", private=True, exist_ok=True)
        assert api.model_info(args.push_to_hub).private, "Target model repo must be private!"
        api.upload_folder(folder_path=str(args.out_dir), repo_id=args.push_to_hub, repo_type="model")
        print(f"Pushed G2P-v5 model to private {args.push_to_hub}!", flush=True)


if __name__ == "__main__":
    main()
