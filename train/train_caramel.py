"""Multi-GPU / Single-GPU PyTorch trainer for Nimruz Caramel-2 Persian TTS.

Works cleanly on:
- Kaggle 2x T4 (16 GB each): torchrun --nproc_per_node=2 --precision fp16 --grad-checkpoint --use-8bit-adam
- Lightning L4 / Vast.ai RTX 4090 / A100: --precision bf16 --grad-checkpoint
- Local CPU / MPS smoke tests: --precision fp32 --max-steps 2

Saves compact trainable-only checkpoints (~445 MB in bf16) with optional automatic
Hugging Face Hub push & resume, plus clean timeout exit (`--max-hours 11.0`) for Kaggle.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nimruz_tts.lora import (
    apply_caramel_hybrid_lora,
    extract_trainable_state_dict,
    load_trainable_state_dict,
)
from nimruz_tts.model_torch import CaramelTorchModel
from train.dataset import CaramelLatentDataset, collate_caramel_batch


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def build_optimizer(params, lr: float, weight_decay: float, use_8bit: bool):
    if use_8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
        except Exception as exc:
            print(f"[warn] bitsandbytes AdamW8bit unavailable ({exc}); falling back to torch.optim.AdamW", flush=True)
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)


def cosine_lr(step: int, warmup: int, total: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup:
        return peak_lr * float(step + 1) / float(max(1, warmup))
    progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def push_ckpt_to_hub(repo_id: str, ckpt_path: Path, state_path: Path, token: str | None) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=f"checkpoints/{ckpt_path.name}", repo_id=repo_id)
    api.upload_file(path_or_fileobj=str(state_path), path_in_repo=f"checkpoints/{state_path.name}", repo_id=repo_id)
    print(f"[hub] Uploaded {ckpt_path.name} to {repo_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Nimruz Caramel-2 Persian TTS (Hybrid LoRA)")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--stop-loss-weight", type=float, default=1.0)
    parser.add_argument("--cfg-drop-rate", type=float, default=0.1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--use-8bit-adam", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--resume", type=Path, default=None, help="Path to ckpt_step_XXXXX.safetensors")
    parser.add_argument("--push-to-hub", type=str, default="", help="Private HF model repo for checkpoint backup")
    parser.add_argument("--max-hours", type=float, default=11.0, help="Graceful stop before Kaggle 12h timeout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-full-mix", action="store_true",
                        help="Require all four Pashmak sources and the expanded replay set")
    args = parser.parse_args()

    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)

    if args.precision == "fp16":
        base_dtype = torch.float16
        trainable_dtype = torch.float32  # Required for GradScaler
        use_scaler = device.type == "cuda"
    elif args.precision == "bf16":
        base_dtype = torch.bfloat16
        trainable_dtype = torch.float32  # Clean master weights in fp32
        use_scaler = False
    else:
        base_dtype = torch.float32
        trainable_dtype = torch.float32
        use_scaler = False

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Starting Caramel-2 Persian training on {device} (world_size={world_size}, precision={args.precision})", flush=True)

    model = CaramelTorchModel.from_pretrained(args.weights_dir, device=device, dtype=base_dtype)
    stats = apply_caramel_hybrid_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        trainable_dtype=trainable_dtype,
    )
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    start_step = 0
    if args.resume is not None and args.resume.exists():
        loaded = load_trainable_state_dict(model, load_file(str(args.resume)))
        state_file = args.resume.with_suffix(".json")
        if state_file.exists():
            start_step = int(json.loads(state_file.read_text()).get("step", 0))
        if is_main:
            print(f"Resumed {loaded} trainable tensors from {args.resume} at step {start_step}", flush=True)

    if is_main:
        print(f"Model stats: {stats}", flush=True)

    raw_model = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable_params, lr=args.lr, weight_decay=args.weight_decay, use_8bit=args.use_8bit_adam)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    effective_batch = args.batch_size * args.grad_accum * world_size
    dataset = CaramelLatentDataset(
        data_dir=args.data_dir,
        tokenizer_path=args.weights_dir / "tokenizer.json",
        seed=args.seed + rank,
        schedule_size=args.max_steps * effective_batch,
        schedule_seed=args.seed,
        skip_rows=start_step * effective_batch,
        require_full_mix=args.require_full_mix,
    )
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=not dataset.full_mix)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None and not dataset.full_mix),
        sampler=sampler,
        collate_fn=collate_caramel_batch,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    if is_main:
        print(f"Dataset ready: {len(dataset.items)} unique clips, {len(dataset)} weighted rows", flush=True)
        counts = Counter(dataset.items[i]["source"] for i in dataset.index_map)
        print(f"Scheduled examples by source: {dict(counts)}", flush=True)
        paired = sum(len(pool) for pool in dataset.by_speaker.values() if len(pool) > 1)
        print(f"Speaker pairing: {paired} eligible clips, {len(dataset.items) - paired} target-only", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.monotonic()
    step = start_step
    epoch = 0
    accum = 0
    run_loss, run_diff, run_stop = 0.0, 0.0, 0.0
    token = os.environ.get("HF_TOKEN") or None

    def save_checkpoint(cur_step: int) -> None:
        if not is_main:
            return
        ckpt_path = args.out_dir / f"ckpt_step_{cur_step:06d}.safetensors"
        state_path = args.out_dir / f"ckpt_step_{cur_step:06d}.json"
        save_file(extract_trainable_state_dict(raw_model, save_dtype=torch.bfloat16), str(ckpt_path))
        state_path.write_text(
            json.dumps(
                {
                    "step": cur_step,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "elapsed_h": round((time.monotonic() - t_start) / 3600.0, 3),
                },
                indent=2,
            )
        )
        print(f"[ckpt] Saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        if args.push_to_hub:
            push_ckpt_to_hub(args.push_to_hub, ckpt_path, state_path, token)

    stop_early = False
    while step < args.max_steps and not stop_early:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1

        for batch in loader:
            if step >= args.max_steps:
                break

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            autocast_enabled = device.type == "cuda" and args.precision in ("bf16", "fp16")
            autocast_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
            is_sync_step = (accum + 1) == args.grad_accum
            sync_ctx = nullcontext() if (world_size == 1 or is_sync_step) else model.no_sync()

            with sync_ctx:
                with torch.amp.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                    out = model(
                        batch["text_tokens"],
                        batch["text_mask"],
                        batch["audio_feats"],
                        batch["audio_mask"],
                        batch["loss_mask"],
                        batch["stop_labels"],
                        cfg_drop_rate=args.cfg_drop_rate,
                        stop_loss_weight=args.stop_loss_weight,
                    )
                    loss = out["loss"] / args.grad_accum

                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            run_loss += float(out["loss"].detach().item())
            run_diff += float(out["diff_loss"].detach().item())
            run_stop += float(out["stop_loss"].detach().item())
            accum += 1

            if accum == args.grad_accum:
                lr = cosine_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                if scaler is not None and scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                step += 1
                accum = 0

                if is_main and (step % args.log_every == 0 or step == 1):
                    denom = args.grad_accum * (args.log_every if step % args.log_every == 0 and step > 1 else 1)
                    elapsed = time.monotonic() - t_start
                    print(
                        f"step {step:5d}/{args.max_steps} | lr={lr:.2e} | "
                        f"loss={run_loss / denom:.4f} (diff={run_diff / denom:.4f}, stop={run_stop / denom:.4f}) | "
                        f"elapsed={elapsed / 60:.1f}m",
                        flush=True,
                    )
                    run_loss = run_diff = run_stop = 0.0

                if step % args.save_every == 0:
                    save_checkpoint(step)

                if (time.monotonic() - t_start) / 3600.0 >= args.max_hours:
                    if is_main:
                        print(f"Reached --max-hours ({args.max_hours}h) at step {step}; saving & exiting cleanly.", flush=True)
                    save_checkpoint(step)
                    stop_early = True
                    break

    if step > start_step and step % args.save_every != 0 and not stop_early:
        save_checkpoint(step)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
