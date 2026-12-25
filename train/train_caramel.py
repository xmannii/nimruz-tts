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
import hashlib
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
    apply_init_checkpoint,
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

    # Validation passes the device index to fork_rng, even on single-GPU jobs.
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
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


def push_ckpt_to_hub(
    repo_id: str, ckpt_path: Path, state_path: Path, token: str | None, hub_prefix: str = "checkpoints",
    verify: bool = False,
) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if not verify:
        api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    head = api.model_info(repo_id, files_metadata=verify)
    if not head.private:
        raise PermissionError("Refusing to publish private checkpoints to a public model")
    from huggingface_hub import CommitOperationAdd
    prefix = hub_prefix.strip("/") or "checkpoints"
    if verify:
        with ckpt_path.open("rb") as f:
            weight_hash = hashlib.file_digest(f, "sha256").hexdigest()
        body = state_path.read_bytes()
        state_hash = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()

        def matches(info):
            files = {s.rfilename: s for s in info.siblings}
            w, j = (files.get(f"{prefix}/{p.name}") for p in (ckpt_path, state_path))
            if not w and not j:
                return False
            if not (info.private and w and w.lfs and w.lfs.sha256 == weight_hash and j
                    and (j.lfs.sha256 == hashlib.sha256(body).hexdigest() if j.lfs else j.blob_id == state_hash)):
                raise FileExistsError(f"Remote checkpoint mismatch at {prefix}/{ckpt_path.stem}")
            return True
        if matches(head):  # Commit succeeded but the client lost the response.
            print(f"[hub] Verified existing {prefix}/{ckpt_path.stem} at {head.sha}", flush=True)
            return
    commit = api.create_commit(repo_id=repo_id, commit_message=f"Save {prefix}/{ckpt_path.stem}",
                      parent_commit=head.sha if verify else None,
                      operations=[CommitOperationAdd(path_in_repo=f"{prefix}/{f.name}",
                                                     path_or_fileobj=str(f)) for f in (ckpt_path, state_path)])
    if verify:
        if not matches(api.model_info(repo_id, revision=commit.oid, files_metadata=True)):
            raise RuntimeError("Missing checkpoint pair after upload")
        print(f"[hub] Verified {prefix}/{ckpt_path.stem} at {commit.oid} sha256={weight_hash}", flush=True)
    print(f"[hub] Uploaded {prefix}/{ckpt_path.name} to {repo_id}", flush=True)


@torch.no_grad()
def validation_loss(model, samples, rank, world_size, device, precision, seed):
    """Fixed examples, fixed diffusion noise and no dropout. Leave training RNG untouched."""
    if not samples or len(samples) % world_size:
        raise ValueError("Validation size must divide evenly across workers")
    total = torch.zeros((), device=device, dtype=torch.float32)
    model.eval()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            if device.type == "cuda":
                torch.cuda.manual_seed(seed + rank)
            torch.random.default_generator.manual_seed(seed + rank)
            for sample in samples[rank::world_size]:
                batch = {k: v.unsqueeze(0).to(device) for k, v in sample.items()}
                with torch.amp.autocast(device.type, enabled=device.type == "cuda" and precision != "fp32",
                                        dtype=torch.float16 if precision == "fp16" else torch.bfloat16):
                    val_kwargs = {"cfg_drop_rate": 0.0}
                    if getattr(model, "style_encoder", None) is not None or getattr(getattr(model, "module", None), "style_encoder", None) is not None:
                        val_kwargs["style_cfg_drop_rate"] = 0.0
                    total += model(**batch, **val_kwargs)["loss"].detach().float()
    finally:
        model.train()
    if world_size > 1:
        dist.all_reduce(total)
    return float(total) / len(samples)


def compatible_resume(meta: dict, run_id: str, max_steps: int, schedule_steps: int) -> bool:
    """Allow extending a completed pilot only inside its original schedule."""
    prior_limit = meta.get("max_steps")
    return (
        meta.get("run_id") == run_id
        and meta.get("schedule_steps", prior_limit) == schedule_steps
        and isinstance(prior_limit, int)
        and (prior_limit == max_steps or
             (meta.get("step") == prior_limit and prior_limit < max_steps <= schedule_steps))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Nimruz Caramel-2 Persian TTS (Hybrid LoRA)")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--full-base-lm", action="store_true", help="Full fine-tune 14L base_lm instead of LoRA on base_lm")
    parser.add_argument("--full-model", action="store_true", help="Unfreeze all 1.1B parameters (base_lm + residual_lm + LocDiT + feat_encoder; RTX 4090 BF16)")
    parser.add_argument("--freeze-feat-encoder", action="store_true", help="With --full-model, keep PatchEncoder (feat_encoder) strictly frozen in base dtype while full-FTing base_lm + residual_lm + LocDiT")
    parser.add_argument("--lora-feat-encoder", action="store_true", help="Also attach LoRA to PatchEncoder (feat_encoder)")
    parser.add_argument("--embed-lr-mult", type=float, default=1.0, help="LR multiplier for base_lm.embed_tokens")
    parser.add_argument("--text-mode", choices=("persian", "phoneme", "hybrid"), default="persian")
    parser.add_argument("--phoneme-map", type=Path, default=None, help="Optional Negara v7.1 JSONL sidecar path")
    parser.add_argument("--pashmak3", action="store_true", help="Enable Pashmak-3 Option 2A defaults (+2 base_lm, +2 residual_lm, ContinuousStyleEncoder, continuation=0.5, phoneme_drop=0.18)")
    parser.add_argument("--extra-base-layers", type=int, default=0, help="Zero-init TransformerBlocks inserted into base_lm")
    parser.add_argument("--extra-res-layers", type=int, default=0, help="Zero-init TransformerBlocks appended to residual_lm")
    parser.add_argument("--enable-style-encoder", action="store_true", help="Attach zero-init 10D ContinuousStyleEncoder to base_lm + LocDiT")
    parser.add_argument("--continuation-prob", type=float, default=0.0, help="Probability of rolling audio-continuation training pairs")
    parser.add_argument("--verified-pairs", type=Path, help="Reviewed JSONL. Use continuation-prob as an exact share of all draws.")
    parser.add_argument(
        "--continuation-sources",
        type=str,
        default="",
        help="Optional comma-separated source names allowed for continuation history pairs only (e.g. 'mana'); targets/refs/val stay unchanged",
    )
    parser.add_argument("--max-prev-patches", type=int, default=64, help="Max previous-chunk audio patches for continuation (64 = 10.24s)")
    parser.add_argument("--max-adjacent-gap-sec", type=float, default=2.5, help="Max inter-utterance gap (seconds) for verified adjacent continuation pairs")
    parser.add_argument("--allow-non-adjacent-continuation", action="store_true", help="Fallback to random same-speaker continuation if no verified adjacent pair exists")
    parser.add_argument("--phoneme-drop-prob", type=float, default=0.0, help="Word-level Persian phoneme dropout probability in hybrid mode")
    parser.add_argument("--style-cfg-drop-rate", type=float, default=0.2, help="Per-sample style vector CFG dropout rate")
    parser.add_argument("--max-total-len", type=int, default=512, help="Maximum unified token+patch sequence length")
    parser.add_argument("--ref-audio-prob", type=float, default=0.75, help="Probability of attaching a same-speaker reference prefix")
    parser.add_argument("--pause-splice-prob", type=float, default=0.15, help="Probability of synthetic <p:200/500/900> latent pause splicing")
    parser.add_argument("--new-layers-lr", type=float, default=None, help="Optional differential LR for newly expanded Pashmak-3 layers and StyleEncoder")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--schedule-steps", type=int, default=None,
                        help="Match a longer LR and data schedule while stopping at max-steps")
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--min-lr", type=float, default=1.5e-5)
    parser.add_argument("--base-lm-lr", type=float, default=None, help="Optional differential LR for base_lm (e.g. 5e-6 in --full-model)")
    parser.add_argument("--acoustic-lr", type=float, default=None, help="Optional differential LR for residual_lm + LocDiT (e.g. 1e-5 in --full-model)")
    parser.add_argument("--feat-enc-lr", type=float, default=None, help="Optional differential LR for feat_encoder (e.g. 5e-6 in --full-model)")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--stop-loss-weight", type=float, default=1.0)
    parser.add_argument("--cfg-drop-rate", type=float, default=0.1)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--use-8bit-adam", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--save-steps", type=int, nargs="+", help="Explicit milestones instead of periodic saves. Always save at normal exit.")
    parser.add_argument("--stop-file", type=Path, help="Single GPU. Finish the update, save and exit when this file appears.")
    parser.add_argument("--verify-hub", action="store_true", help="Require an existing private repo and verify both uploaded files.")
    parser.add_argument("--run-manifest", type=Path, help="Public-safe recipe and input hashes for checkpoint metadata")
    parser.add_argument("--resume", type=Path, default=None, help="Path to ckpt_step_XXXXX.safetensors")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Warm-start trainable weights from a prior checkpoint at step 0 with a fresh LR schedule",
    )
    parser.add_argument(
        "--min-hnr",
        type=float,
        default=0.0,
        help="Optional minimum HNR filter for Persian clips (e.g. 0.72 for Stage-2B Studio Polish Cooldown)",
    )
    parser.add_argument(
        "--exclude-sources",
        type=str,
        default="",
        help="Optional comma-separated source names to exclude (e.g. 'yodas2_sidon')",
    )
    parser.add_argument(
        "--max-speaker-share",
        type=float,
        default=0.0,
        help="Optional max share per speaker in coverage passes (e.g. 0.15 to prevent single-speaker Mana dominance in Stage 2B)",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help="Optional audited private recovery allowlist JSONL (id + text_hash + approved=true, control!=true); admitted strictly as normal targets only; requires --frozen-val",
    )
    parser.add_argument(
        "--frozen-val",
        type=Path,
        default=None,
        help="Optional frozen validation JSONL (id + text_hash, e.g. validation_frozen.jsonl) preserving the exact 96 held-out validation texts",
    )
    parser.add_argument("--push-to-hub", type=str, default="", help="Private HF model repo for checkpoint backup")
    parser.add_argument("--hub-prefix", type=str, default="checkpoints", help="Subfolder inside --push-to-hub repo")
    parser.add_argument("--max-hours", type=float, default=11.0, help="Graceful stop before Kaggle 12h timeout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-full-mix", action="store_true",
                        help="Require all four Pashmak sources and the expanded replay set")
    parser.add_argument("--health-steps", type=int, default=0, help="Check initial updates in the same training run")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--first-save", type=int, default=0)
    parser.add_argument("--validation-per-source", type=int, default=0)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--deadline", type=float, default=None, help="Absolute monotonic session cutoff")
    args = parser.parse_args()
    if args.pashmak3:
        if args.extra_base_layers == 0:
            args.extra_base_layers = 2
        if args.extra_res_layers == 0:
            args.extra_res_layers = 2
        args.enable_style_encoder = True
        if args.continuation_prob == 0.0:
            args.continuation_prob = 0.50
        if args.text_mode == "hybrid" and args.phoneme_drop_prob == 0.0:
            args.phoneme_drop_prob = 0.18
        if args.max_total_len == 512:
            args.max_total_len = 640
    schedule_steps = args.max_steps if args.schedule_steps is None else args.schedule_steps
    if schedule_steps < args.max_steps:
        parser.error("schedule-steps cannot be smaller than max-steps")
    if args.health_steps < 0 or args.health_steps > args.max_steps:
        parser.error("health-steps must be between 0 and max-steps")
    if args.resume is not None and args.init_from is not None:
        parser.error("Cannot pass both --resume and --init-from")

    rank, local_rank, world_size, device = setup_distributed()
    if (args.stop_file or args.verified_pairs) and world_size != 1:
        parser.error("The stop file and verified-pair schedule require a single process")
    if args.verified_pairs and (not args.init_from or args.resume or not args.full_model
                                or not args.freeze_feat_encoder or args.pashmak3 or not args.frozen_val):
        parser.error("Verified histories require a fresh full-model warm start with frozen encoder and validation split")
    manifest = json.loads(args.run_manifest.read_text()) if args.run_manifest else None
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
    wants_p3_upgrade = (
        args.extra_base_layers > 0
        or args.extra_res_layers > 0
        or (args.enable_style_encoder and model.style_encoder is None)
    )

    init_state = load_file(str(args.init_from)) if args.init_from is not None else None
    init_is_already_p3 = False
    if init_state is not None:
        base_orig_n = len(model.base_lm.layers)
        res_orig_n = len(model.residual_lm.layers)
        init_is_already_p3 = any(
            k.startswith("style_encoder.")
            or (k.startswith("base_lm.layers.") and int(k.split(".")[2]) >= base_orig_n)
            or (k.startswith("residual_lm.layers.") and int(k.split(".")[2]) >= res_orig_n)
            for k in init_state
        )

    # When upgrading from a Pashmak-2 checkpoint into Pashmak-3, merge Pashmak-2 weights onto
    # the original 14L/4L stack FIRST so newly inserted Pashmak-3 blocks remain strictly zero-init.
    p3_pre_applied = False
    if init_state is not None and wants_p3_upgrade and not init_is_already_p3:
        direct_loaded, lora_merged = apply_init_checkpoint(
            model,
            init_state,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
        if direct_loaded + lora_merged == 0:
            raise ValueError(f"Loaded 0 matching trainable tensors from --init-from {args.init_from}")
        p3_pre_applied = True
        if is_main:
            print(
                f"Warm-started base model from Pashmak-2 {args.init_from} "
                f"({direct_loaded} direct tensors, {lora_merged} auto-merged LoRA layers) before Pashmak-3 upgrade",
                flush=True,
            )

    if wants_p3_upgrade:
        p3_info = model.upgrade_to_pashmak3(
            extra_base_layers=args.extra_base_layers,
            extra_res_layers=args.extra_res_layers,
            enable_style_encoder=args.enable_style_encoder,
        )
        if is_main:
            print(f"Upgraded model to Pashmak-3: {p3_info}", flush=True)
            model.save_config(args.out_dir / "config.json")

    stats = apply_caramel_hybrid_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        trainable_dtype=trainable_dtype,
        full_base_lm=args.full_base_lm,
        lora_feat_encoder=args.lora_feat_encoder,
        full_model=args.full_model,
        freeze_feat_encoder=args.freeze_feat_encoder,
    )
    if args.grad_checkpoint:
        model.set_gradient_checkpointing(True)

    start_step = 0
    best_step, best_loss = None, None
    if args.verified_pairs:
        trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if (p3_pre_applied or set(trainable) != set(init_state)
                or any(trainable[k].shape != v.shape or v.dtype != torch.bfloat16 for k, v in init_state.items())):
            raise ValueError("Phase 2 parent does not exactly match the trainable BF16 tensors")
    if init_state is not None and not p3_pre_applied:
        direct_loaded, lora_merged = apply_init_checkpoint(
            model,
            init_state,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )
        if direct_loaded + lora_merged == 0:
            raise ValueError(f"Loaded 0 matching trainable tensors from --init-from {args.init_from}")
        if args.verified_pairs and any(not torch.equal(p.detach().to(device="cpu", dtype=torch.bfloat16),
                                                       init_state[k]) for k, p in trainable.items()):
            raise ValueError("Phase 2 failed step-zero parent parity")
        if is_main:
            print(
                f"Warm-started from {args.init_from} ({direct_loaded} direct tensors, {lora_merged} auto-merged LoRA layers; fresh step=0 schedule)",
                flush=True,
            )
    elif args.resume is not None:
        if args.run_id:
            meta = json.loads(args.resume.with_suffix(".json").read_text())
            best_step, best_loss = meta.get("best_step"), meta.get("best_validation_loss")
            if not compatible_resume(meta, args.run_id, args.max_steps, schedule_steps):
                raise ValueError("Incompatible checkpoint recipe or schedule")

        loaded = load_trainable_state_dict(model, load_file(str(args.resume)))
        if args.run_id and loaded != sum(p.requires_grad for p in model.parameters()):
            raise ValueError("Incomplete trainable checkpoint")
        state_file = args.resume.with_suffix(".json")
        if state_file.exists():
            start_step = int(json.loads(state_file.read_text()).get("step", 0))
        if is_main:
            print(f"Resumed {loaded} trainable tensors from {args.resume} at step {start_step}", flush=True)

    if is_main:
        print(f"Model stats: {stats}", flush=True)

    raw_model = model
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=False,
                    gradient_as_bucket_view=True)

    # Build parameter groups with optional differential learning rates per submodule
    base_lr_mult = (args.base_lm_lr / args.lr) if args.base_lm_lr is not None else 1.0
    acoustic_lr_mult = (args.acoustic_lr / args.lr) if args.acoustic_lr is not None else 1.0
    feat_lr_mult = (args.feat_enc_lr / args.lr) if args.feat_enc_lr is not None else 1.0
    new_lr_mult = (args.new_layers_lr / args.lr) if args.new_layers_lr is not None else 1.0
    exp_base_prefixes = tuple(f"base_lm.layers.{i}." for i in getattr(raw_model, "expanded_base_layers", ()))
    exp_res_prefixes = tuple(f"residual_lm.layers.{i}." for i in getattr(raw_model, "expanded_res_layers", ()))

    groups_by_bucket: dict[str, tuple[float, list]] = {
        "embed": (base_lr_mult * args.embed_lr_mult, []),
        "new_layers": (new_lr_mult, []),
        "base_lm": (base_lr_mult, []),
        "feat_encoder": (feat_lr_mult, []),
        "acoustic": (acoustic_lr_mult, []),
        "other": (1.0, []),
    }
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        clean = n.removeprefix("module.")
        if clean.startswith("style_encoder.") or clean.startswith(exp_base_prefixes) or clean.startswith(exp_res_prefixes):
            groups_by_bucket["new_layers"][1].append(p)
        elif "base_lm.embed_tokens" in clean:
            groups_by_bucket["embed"][1].append(p)
        elif clean.startswith("base_lm."):
            groups_by_bucket["base_lm"][1].append(p)
        elif clean.startswith("feat_encoder."):
            groups_by_bucket["feat_encoder"][1].append(p)
        elif clean.startswith("residual_lm.") or clean.startswith("estimator.") or clean.startswith("feat_decoder."):
            groups_by_bucket["acoustic"][1].append(p)
        else:
            groups_by_bucket["other"][1].append(p)

    trainable_params = []
    param_groups = []
    for bucket, (mult, plist) in groups_by_bucket.items():
        if plist:
            trainable_params.extend(plist)
            param_groups.append({"params": plist, "lr": args.lr * mult, "lr_mult": mult, "group_name": bucket})
    if is_main:
        summary_lr = {g["group_name"]: f"{g['lr']:.2e} ({sum(p.numel() for p in g['params'])/1e6:.1f}M)" for g in param_groups}
        print(f"Optimizer LR groups: {summary_lr}", flush=True)
    optimizer = build_optimizer(param_groups, lr=args.lr, weight_decay=args.weight_decay, use_8bit=args.use_8bit_adam)
    if args.health_steps and args.use_8bit_adam and isinstance(optimizer, torch.optim.AdamW):
        raise RuntimeError("8-bit AdamW unavailable. Stopping before allocating full optimizer state.")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=256.0 if args.health_steps else 65536.0) if device.type == "cuda" else None

    continuation_sources = [s.strip() for s in args.continuation_sources.split(",") if s.strip()]
    effective_batch = args.batch_size * args.grad_accum * world_size
    dataset = CaramelLatentDataset(
        data_dir=args.data_dir,
        tokenizer_path=args.weights_dir / "tokenizer.json",
        ref_audio_prob=args.ref_audio_prob,
        pause_splice_prob=args.pause_splice_prob,
        max_total_len=args.max_total_len,
        seed=args.seed + rank,
        schedule_size=schedule_steps * effective_batch,
        schedule_seed=args.seed,
        skip_rows=start_step * effective_batch,
        require_full_mix=args.require_full_mix,
        text_mode=args.text_mode,
        phoneme_map_path=args.phoneme_map,
        validation_per_source=args.validation_per_source, coverage=args.coverage,
        min_hnr=args.min_hnr,
        exclude_sources=[s.strip() for s in args.exclude_sources.split(",") if s.strip()],
        max_speaker_share=args.max_speaker_share,
        continuation_prob=args.continuation_prob,
        max_prev_patches=args.max_prev_patches,
        verified_adjacent_only=not args.allow_non_adjacent_continuation,
        max_adjacent_gap_sec=args.max_adjacent_gap_sec,
        continuation_sources=continuation_sources,
        verified_pairs=args.verified_pairs,
        allowlist_path=args.allowlist,
        frozen_val_path=args.frozen_val,
        phoneme_drop_prob=args.phoneme_drop_prob,
        include_style_vec=(getattr(raw_model, "style_encoder", None) is not None),
    )
    sampler = None
    if args.verified_pairs:
        print(f"[pairs] {dataset.pair_summary}", flush=True)
    if manifest and manifest.get("recipe") == "pashmak31":
        if (len(dataset.items) != 112416 + 800 or len(dataset.validation_samples) != 96
                or dataset.allowlist_stats["admitted_clips"] != 11478
                or sum(row["source"] == "caramel2_replay" for row in dataset.items) != 800
                or sum(dataset.items[i]["source"] == "caramel2_replay" for i in dataset.index_map) != len(dataset) // 20):
            raise ValueError("Unexpected Pashmak 3.1 training split or replay schedule")
        if manifest["phase"] == 2 and (not args.verified_pairs
                or dataset.pair_summary["sha256"] != manifest["pairs_sha256"]
                or dataset.pair_summary["planned"] != 640):
            raise ValueError("Phase 2 requires the exact approved continuation plan")
        if manifest["phase"] == 1 and (args.verified_pairs or args.continuation_prob):
            raise ValueError("Phase 1 requires zero history")
        if len(trainable_params) != 303 or any(p.dtype != torch.float32 for p in trainable_params):
            raise ValueError("Expected 303 FP32 trainable tensors")
        print("[preflight] Verified 303 trainable tensors, 113216 training clips, 96 held out", flush=True)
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
        al_stats = getattr(dataset, "allowlist_stats", {})
        if al_stats.get("enabled") or al_stats.get("frozen_val_clips"):
            print(f"Auditable recovery/frozen-val: {al_stats}", flush=True)
        if args.continuation_prob > 0.0:
            adj_map = getattr(dataset, "adjacent_prev", {})
            adj_by_src = getattr(dataset, "adjacent_counts_by_source", {})
            adj_500 = sum(1 for i in dataset.index_map[: 500 * effective_batch] if i in adj_map)
            adj_1000 = sum(1 for i in dataset.index_map[: 1000 * effective_batch] if i in adj_map)
            adj_total = sum(1 for i in dataset.index_map if i in adj_map)
            print(
                f"Verified adjacent continuation (strict={getattr(dataset, 'verified_adjacent_only', True)}, "
                f"sources={getattr(dataset, 'continuation_sources', None) or 'all'}, "
                f"gap<={getattr(dataset, 'max_adjacent_gap_sec', 2.5)}s, p={args.continuation_prob:.2f}): "
                f"{len(adj_map)} unique pairs {adj_by_src} | "
                f"eligible draws: {adj_500} by step 500, {adj_1000} by step 1000, {adj_total} total",
                flush=True,
            )
        pm = getattr(dataset, "phoneme_map", None)
        if pm:
            tagged_ids = {
                r["id"]
                for r in dataset.items
                if r.get("id") in pm and "<en>" in pm[r["id"]]
            }
            if tagged_ids:
                tagged_by_src = Counter(r["source"] for r in dataset.items if r.get("id") in tagged_ids)
                draws_500 = sum(1 for i in dataset.index_map[: 500 * effective_batch] if dataset.items[i].get("id") in tagged_ids)
                draws_1000 = sum(1 for i in dataset.index_map[: 1000 * effective_batch] if dataset.items[i].get("id") in tagged_ids)
                print(
                    f"Tagged <en> mixed clips (post-filter): {len(tagged_ids)} unique {dict(tagged_by_src)} | "
                    f"scheduled draws: {draws_500} by step 500, {draws_1000} by step 1000",
                    flush=True,
                )

    if args.health_steps:
        if len(loader) == 0 and start_step < args.max_steps:
            raise RuntimeError("Empty training loader")
        gate = min(args.max_steps, start_step + args.health_steps)
        if is_main:
            print(f"[health] Checking {gate-start_step} updates through step {gate} in this run", flush=True)
    else:
        gate = None
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t_start = time.monotonic()
    cutoff = args.deadline or (t_start + args.max_hours * 3600)
    step = start_step
    epoch = 0
    accum = 0
    micro_count = 0
    run_loss, run_diff, run_stop = 0.0, 0.0, 0.0
    token = os.environ.get("HF_TOKEN") or None

    def save_checkpoint(cur_step: int) -> None:
        nonlocal best_step, best_loss
        score = None
        if args.validation_per_source or args.frozen_val is not None:
            score = validation_loss(model, dataset.validation_samples, rank, world_size,
                                    device, args.precision, args.seed + 20000)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation loss")
            if best_loss is None or score < best_loss:
                best_step, best_loss = cur_step, score
            if is_main:
                print(f"[validation] step={cur_step} loss={score:.6f} best_step={best_step} best_loss={best_loss:.6f}", flush=True)
        raw_stats = getattr(dataset, "runtime_stats", {})
        stat_keys = (
            "total_items",
            "cont_with_ref",
            "cont_no_ref",
            "cont_src_mana",
            "cont_src_podcast_studio",
            "cont_src_podcast_studio_p2",
            "cont_src_yodas2_sidon",
            "cont_src_nava_yt",
            "cont_src_other",
            "ref_dropped_budget",
            "hist_dropped_budget",
            "single_with_ref",
            "single_no_ref",
        )
        if raw_stats:
            vec = torch.tensor([int(raw_stats.get(k, 0)) for k in stat_keys], dtype=torch.long, device=device)
            if world_size > 1:
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            all_rank_stats = {k: int(v) for k, v in zip(stat_keys, vec.tolist())}
        else:
            all_rank_stats = {}
        cont_draws_by_source = {
            src: int(all_rank_stats.get(f"cont_src_{src}", 0))
            for src in ("mana", "podcast_studio", "podcast_studio_p2", "yodas2_sidon", "nava_yt", "other")
            if int(all_rank_stats.get(f"cont_src_{src}", 0)) > 0
        }
        if not is_main:
            return
        if args.verified_pairs:
            expected = sum(pos < cur_step * effective_batch for pos in dataset.verified_plan)
            if (all_rank_stats["cont_with_ref"] != expected or all_rank_stats["cont_no_ref"]
                    or all_rank_stats["hist_dropped_budget"] or all_rank_stats["ref_dropped_budget"]):
                raise RuntimeError("Observed continuation or reference counts differ from the verified plan")
            print(f"[pairs] step={cur_step} {dataset.pair_stats()}", flush=True)
        ckpt_path = args.out_dir / f"ckpt_step_{cur_step:06d}.safetensors"
        state_path = args.out_dir / f"ckpt_step_{cur_step:06d}.json"
        save_file(extract_trainable_state_dict(raw_model, save_dtype=torch.bfloat16), str(ckpt_path))
        state_path.write_text(
            json.dumps(
                {
                    "step": cur_step,
                    "validation_loss": score,
                    "best_step": best_step,
                    "best_validation_loss": best_loss,
                    "run_id": args.run_id,
                    "run_manifest": manifest,
                    "verified_pair_stats": dataset.pair_stats() if args.verified_pairs else None,
                    "max_steps": args.max_steps,
                    "schedule_steps": schedule_steps,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "full_model": args.full_model,
                    "freeze_feat_encoder": args.freeze_feat_encoder,
                    "full_base_lm": args.full_base_lm,
                    "lora_feat_encoder": args.lora_feat_encoder,
                    "text_mode": args.text_mode,
                    "embed_lr_mult": args.embed_lr_mult,
                    "pashmak3": getattr(raw_model, "cfg", {}).get("pashmak3"),
                    "extra_base_layers": args.extra_base_layers,
                    "extra_res_layers": args.extra_res_layers,
                    "continuation_prob": args.continuation_prob,
                    "continuation_sources": getattr(dataset, "continuation_sources", []),
                    "max_prev_patches": args.max_prev_patches,
                    "verified_adjacent_only": getattr(dataset, "verified_adjacent_only", True),
                    "adjacent_pairs_by_source": getattr(dataset, "adjacent_counts_by_source", {}),
                    "cont_draws_by_source_all_ranks": cont_draws_by_source,
                    "dataset_runtime_stats_all_ranks": all_rank_stats,
                    "allowlist_stats": getattr(dataset, "allowlist_stats", {}),
                    "phoneme_drop_prob": args.phoneme_drop_prob,
                    "elapsed_h": round((time.monotonic() - t_start) / 3600.0, 3),
                },
                indent=2,
            )
        )
        print(f"[ckpt] Saved {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB) | all_ranks_data={all_rank_stats}", flush=True)
        if args.push_to_hub:
            for attempt in range(4):
                try:
                    push_ckpt_to_hub(args.push_to_hub, ckpt_path, state_path, token, hub_prefix=args.hub_prefix,
                                     verify=args.verify_hub)
                    break
                except Exception as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if (attempt == 3 or isinstance(exc, (PermissionError, FileExistsError))
                            or (status is not None and status < 500 and status not in {408, 429})):
                        raise
                    delay = 10 * (2 ** attempt)
                    print(f"[hub] {type(exc).__name__}, retrying checkpoint in {delay}s", flush=True)
                    time.sleep(delay)
            if args.run_id:
                # Keep only the newest local pair after the next atomic Hub commit succeeds.
                for prev in args.out_dir.glob("ckpt_step_*.safetensors"):
                    meta = prev.with_suffix(".json")
                    if (prev != ckpt_path and meta.exists()
                            and json.loads(meta.read_text()).get("run_id") == args.run_id):
                        prev.unlink()
                        meta.unlink()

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
                    fwd_kwargs = {
                        "cfg_drop_rate": args.cfg_drop_rate,
                        "stop_loss_weight": args.stop_loss_weight,
                    }
                    if getattr(raw_model, "style_encoder", None) is not None:
                        fwd_kwargs["style_vec"] = batch.get("style_vec")
                        fwd_kwargs["style_cfg_drop_rate"] = args.style_cfg_drop_rate
                    out = model(
                        batch["text_tokens"],
                        batch["text_mask"],
                        batch["audio_feats"],
                        batch["audio_mask"],
                        batch["loss_mask"],
                        batch["stop_labels"],
                        **fwd_kwargs,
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
            micro_count += 1

            if accum == args.grad_accum:
                lr = cosine_lr(step, args.warmup_steps, schedule_steps, args.lr, args.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * pg.get("lr_mult", 1.0)

                scaled = scaler is not None and scaler.is_enabled()
                if scaled:
                    scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                if args.health_steps:
                    # DDP synchronizes gradients. Check rank-local losses as well.
                    status = torch.tensor([
                        not all(math.isfinite(v) for v in (run_loss, run_diff, run_stop)),
                        not math.isfinite(float(norm)), float(norm) == 0,
                        time.monotonic() >= cutoff,
                    ], dtype=torch.int32, device=device)
                    if world_size > 1:
                        dist.all_reduce(status, op=dist.ReduceOp.MAX)
                    bad_loss, bad_grad, zero_grad, timed_out = status.tolist()
                    if bad_loss or zero_grad:
                        raise FloatingPointError(f"Unhealthy update {step + 1}: invalid loss or zero gradients")
                    if bad_grad:
                        if not scaled or scaler.get_scale() <= 1:
                            raise FloatingPointError(f"Nonfinite gradients at update {step + 1}")
                        scaler.update(new_scale=scaler.get_scale() / 2)
                        optimizer.zero_grad(set_to_none=True)
                        accum = micro_count = 0
                        run_loss = run_diff = run_stop = 0.0
                        if is_main:
                            print(f"[health] FP16 overflow, update skipped. Scale {scaler.get_scale()}", flush=True)
                        continue
                if scaled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                accum = 0
                if step == gate:
                    # Check updated parameters without allocating a model-sized mask.
                    bad = torch.zeros((), device=device, dtype=torch.bool)
                    for p in trainable_params:
                        bad.logical_or_(~torch.isfinite(p.detach().norm()))
                    bad = bad.int()
                    if world_size > 1:
                        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                    if bad.item():
                        raise FloatingPointError("Nonfinite parameters after initial updates")
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        peak = torch.cuda.max_memory_allocated(device) / 2**30
                        total = torch.cuda.get_device_properties(device).total_memory / 2**30
                        print(f"[health] rank={rank} peak allocated {peak:.2f}/{total:.2f} GiB", flush=True)
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        print(f"[health] PASS at step {step}. Continuing to {args.max_steps} without restart.", flush=True)

                if step % args.log_every == 0 or step == start_step + 1 or (gate and step <= gate):
                    if is_main:
                        elapsed = time.monotonic() - t_start
                        print(
                            f"step {step:5d}/{args.max_steps} | lr={lr:.2e} | "
                            f"loss={run_loss / micro_count:.4f} (diff={run_diff / micro_count:.4f}, stop={run_stop / micro_count:.4f}) | "
                            f"grad={float(norm):.3g} | elapsed={elapsed / 60:.1f}m", flush=True,
                        )
                    run_loss = run_diff = run_stop = 0.0
                    micro_count = 0

                if not args.health_steps:
                    timeout = torch.tensor(int(time.monotonic() - t_start >= args.max_hours * 3600), device=device)
                    if world_size > 1:
                        dist.broadcast(timeout, src=0)
                    timed_out = timeout.item()
                if timed_out and gate and step < gate:
                    raise RuntimeError("Session time limit reached before passing health checks")
                requested_stop = args.stop_file is not None and args.stop_file.exists()
                if requested_stop and gate and step < gate:
                    raise RuntimeError("Stop requested before passing health checks")
                milestone = (step in args.save_steps if args.save_steps is not None
                             else step == args.first_save or step % args.save_every == 0)
                if milestone or requested_stop or timed_out or step == args.max_steps:
                    save_checkpoint(step)
                    if world_size > 1:
                        dist.barrier()
                if requested_stop or timed_out or step == args.max_steps:
                    if requested_stop:
                        print(f"Stop requested. Saved step {step}.", flush=True)
                    if timed_out and is_main:
                        print(f"Time limit reached at step {step}. Rerun to resume.", flush=True)
                    stop_early = True
                    break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
