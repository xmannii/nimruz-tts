"""Fine-tune Reza2kn/negara-g2p-clean-v7.1 (32 MB ByT5, Apache-2.0) into Nimruz G2P-v2.

Runs locally on Apple M4 MPS (~15 min, $0.00) or Kaggle T4 (~10 min) and exports a
drop-in Hugging Face Seq2Seq checkpoint compatible with `nimruz_tts.g2p_negara.NegaraG2P`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class G2PPairDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.rows: List[Dict[str, str]] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.rows[idx]


def _char_edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


@torch.inference_mode()
def evaluate_g2p(model, tokenizer, rows: List[Dict[str, str]], device: torch.device, batch_size: int = 32) -> Dict[str, float]:
    model.eval()
    exact = 0
    ed_sum = 0
    ref_len = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        enc = tokenizer([r["surface"] for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        limit = min(512, max(32, int(enc.input_ids.shape[1] * 1.4) + 16))
        ids = model.generate(**enc, max_new_tokens=limit, num_beams=1)
        preds = [p.strip() for p in tokenizer.batch_decode(ids, skip_special_tokens=True)]
        for r, pred in zip(chunk, preds):
            ref = r["phoneme"].strip()
            if pred == ref:
                exact += 1
            ed_sum += _char_edit_distance(ref, pred)
            ref_len += max(1, len(ref))
    model.train()
    return {
        "exact_match": round(exact / max(1, len(rows)), 4),
        "per": round(ed_sum / max(1, ref_len), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Negara v7.1 into Nimruz G2P-v2")
    parser.add_argument("--base-model", default="weights/negara-g2p-v7.1")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--val-gold-jsonl", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--push-to-hub", default="", help="Optional private HF model repo (e.g. xmanii/nimruz-g2p-v2)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    local_only = Path(args.base_model).exists()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=local_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base_model, local_files_only=local_only).to(device)

    train_ds = G2PPairDataset(args.train_jsonl)
    val_ds = G2PPairDataset(args.val_jsonl)
    val_gold_ds = G2PPairDataset(args.val_gold_jsonl) if (args.val_gold_jsonl and args.val_gold_jsonl.exists()) else None

    # Measure baseline BEFORE fine-tuning!
    base_corpus = evaluate_g2p(model, tokenizer, val_ds.rows[:200], device=device)
    base_gold = evaluate_g2p(model, tokenizer, val_gold_ds.rows, device=device) if val_gold_ds else None
    print(
        f"[baseline epoch 0] device={device} | corpus_exact={base_corpus['exact_match']:.4f} corpus_PER={base_corpus['per']:.4f}"
        + (f" | gold_exact={base_gold['exact_match']:.4f} gold_PER={base_gold['per']:.4f}" if base_gold else ""),
        flush=True,
    )

    def collate(batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        enc = tokenizer([b["surface"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=False)
        lbl = tokenizer(text_target=[b["phoneme"] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=256).input_ids
        lbl[lbl == tokenizer.pad_token_id] = -100
        enc["labels"] = lbl
        return enc

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    total_steps = max(1, len(loader) * args.epochs)
    warmup = max(1, int(0.06 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = float("inf")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            step += 1
            if step <= warmup:
                lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = args.lr * 0.1 + 0.45 * args.lr * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach().item())
            if step % 150 == 0:
                print(
                    f"  step {step:4d}/{total_steps} | lr={lr:.2e} | loss={running / max(1, step - (epoch - 1) * len(loader)):.4f} | "
                    f"elapsed={(time.monotonic() - t0) / 60:.1f}m",
                    flush=True,
                )

        corpus_m = evaluate_g2p(model, tokenizer, val_ds.rows[:200], device=device)
        gold_m = evaluate_g2p(model, tokenizer, val_gold_ds.rows, device=device) if val_gold_ds else None
        # Joint selection score: keep general corpus PER tight while crushing hard Iranian Persian gold PER
        score = (0.5 * corpus_m["per"] + 0.5 * gold_m["per"]) if gold_m else corpus_m["per"]
        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={running / max(1, len(loader)):.4f} | "
            f"corpus_exact={corpus_m['exact_match']:.4f} corpus_PER={corpus_m['per']:.4f}"
            + (f" | gold_exact={gold_m['exact_match']:.4f} gold_PER={gold_m['per']:.4f}" if gold_m else "")
            + f" | elapsed={(time.monotonic() - t0) / 60:.1f}m",
            flush=True,
        )
        if score <= best_score:
            best_score = score
            model.save_pretrained(args.out_dir)
            tokenizer.save_pretrained(args.out_dir)
            base_overlay = Path(args.base_model) / "overlay.json"
            if base_overlay.exists():
                shutil.copy2(base_overlay, args.out_dir / "overlay.json")
            summary = {
                "epoch": epoch,
                "baseline_corpus": base_corpus,
                "baseline_gold": base_gold,
                "best_corpus": corpus_m,
                "best_gold": gold_m,
            }
            (args.out_dir / "g2p_v2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(args.push_to_hub, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(args.push_to_hub).private:
            raise PermissionError("Refusing to push private G2P-v2 model to a public repo")
        api.upload_folder(folder_path=str(args.out_dir), repo_id=args.push_to_hub, repo_type="model")
        print(f"Uploaded Nimruz G2P-v2 to private repo {args.push_to_hub}", flush=True)


if __name__ == "__main__":
    main()
