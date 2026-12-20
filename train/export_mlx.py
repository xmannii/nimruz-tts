"""Merge trained Hybrid LoRA checkpoint(s) (with optional WARP averaging) into standalone Caramel-2 safetensors.

Example (single checkpoint):
    python -m train.export_mlx --weights-dir weights/caramel-2 \
        --checkpoints outputs/run1/ckpt_step_001000.safetensors:1.0 \
        --out-dir outputs/exported_pilot

Example (3-way WARP averaging matching caramel-2-tr):
    python -m train.export_mlx --weights-dir weights/caramel-2 \
        --checkpoints ckpt_003000.safetensors:0.35 ckpt_003750.safetensors:0.25 ckpt_004500.safetensors:0.40 \
        --out-dir outputs/exported_final
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file

from nimruz_tts.lora import (
    apply_caramel_hybrid_lora,
    apply_init_checkpoint,
    load_trainable_state_dict,
    merge_caramel_lora,
)
from nimruz_tts.model_torch import CaramelTorchModel


def warp_average_checkpoints(specs: List[Tuple[Path, float]]) -> Dict[str, torch.Tensor]:
    total_w = sum(w for _, w in specs)
    if total_w <= 0:
        raise ValueError("Sum of checkpoint weights must be > 0")

    avg: Dict[str, torch.Tensor] = {}
    for path, w in specs:
        norm_w = w / total_w
        sd = load_file(str(path))
        for k, v in sd.items():
            vf = v.float() * norm_w
            avg[k] = vf if k not in avg else (avg[k] + vf)
    return {k: v.to(torch.bfloat16) for k, v in avg.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="WARP-average & merge LoRA checkpoints into standalone Caramel-2 model")
    parser.add_argument("--weights-dir", type=Path, required=True, help="Base naklecha/caramel-2 weights dir")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="path.safetensors[:weight] list")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument(
        "--base-init-checkpoint",
        type=Path,
        default=None,
        help="Optional Pashmak-2 init checkpoint to merge into base weights BEFORE upgrading to Pashmak-3",
    )
    args = parser.parse_args()

    specs: List[Tuple[Path, float]] = []
    for raw in args.checkpoints:
        if ":" in raw:
            p_str, w_str = raw.rsplit(":", 1)
            specs.append((Path(p_str), float(w_str)))
        else:
            specs.append((Path(raw), 1.0))

    print(f"Averaging {len(specs)} trainable checkpoint(s)...", flush=True)
    merged_trainable = warp_average_checkpoints(specs)

    model = CaramelTorchModel.from_pretrained(args.weights_dir, device="cpu", dtype=torch.bfloat16)
    if args.base_init_checkpoint is not None:
        d_cnt, m_cnt = apply_init_checkpoint(
            model, load_file(str(args.base_init_checkpoint)), lora_r=args.lora_r, lora_alpha=args.lora_alpha
        )
        print(f"Pre-merged base init checkpoint {args.base_init_checkpoint} ({d_cnt} direct, {m_cnt} LoRA).", flush=True)

    # Auto-detect Pashmak-3 architectural expansion from checkpoint keys
    orig_base_n = len(model.base_lm.layers)
    orig_res_n = len(model.residual_lm.layers)
    ckpt_base_idxs = {int(k.split(".")[2]) for k in merged_trainable if k.startswith("base_lm.layers.")}
    ckpt_res_idxs = {int(k.split(".")[2]) for k in merged_trainable if k.startswith("residual_lm.layers.")}
    extra_base = max(0, (max(ckpt_base_idxs) + 1 - orig_base_n) if ckpt_base_idxs else 0)
    extra_res = max(0, (max(ckpt_res_idxs) + 1 - orig_res_n) if ckpt_res_idxs else 0)
    has_style_enc = any(k.startswith("style_encoder.") for k in merged_trainable)
    if extra_base > 0 or extra_res > 0 or (has_style_enc and model.style_encoder is None):
        p3_info = model.upgrade_to_pashmak3(
            extra_base_layers=extra_base,
            extra_res_layers=extra_res,
            enable_style_encoder=has_style_enc,
        )
        print(f"Detected Pashmak-3 checkpoint architecture: {p3_info}", flush=True)

    # Auto-detect full_model / full_base_lm / lora_feat_encoder directly from checkpoint keys
    exp_base_set = set(model.expanded_base_layers)
    exp_res_set = set(model.expanded_res_layers)
    has_any_lora = any(".lora_A" in k for k in merged_trainable)
    has_base_lora = any(k.startswith("base_lm.") and ".lora_A" in k for k in merged_trainable)
    has_orig_base_full = any(
        k.startswith("base_lm.layers.")
        and int(k.split(".")[2]) not in exp_base_set
        and ".weight" in k
        and ".lora_" not in k
        for k in merged_trainable
    )
    has_orig_acoustic_full = any(
        (
            k.startswith("estimator.")
            or k.startswith("feat_decoder.")
            or k.startswith("feat_encoder.")
            or (k.startswith("residual_lm.layers.") and int(k.split(".")[2]) not in exp_res_set)
        )
        and ".weight" in k
        and ".lora_" not in k
        for k in merged_trainable
    )
    full_model = (not has_any_lora) and has_orig_base_full and has_orig_acoustic_full
    full_base_lm = has_orig_base_full and not has_base_lora
    lora_feat_encoder = any(k.startswith("feat_encoder.") and ".lora_A" in k for k in merged_trainable)

    apply_caramel_hybrid_lora(
        model,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=0.0,
        trainable_dtype=torch.bfloat16,
        full_base_lm=full_base_lm,
        lora_feat_encoder=lora_feat_encoder,
        full_model=full_model,
    )
    n_loaded = load_trainable_state_dict(model, merged_trainable)
    n_merged = merge_caramel_lora(model)
    print(
        f"Loaded {n_loaded} trainable tensors (full_model={full_model}, full_base_lm={full_base_lm}, "
        f"lora_feat_encoder={lora_feat_encoder}) and merged {n_merged} LoRA layers.",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_model = args.out_dir / "model.safetensors"
    model.save_pretrained_weights(out_model)
    model.save_config(args.out_dir / "config.json")

    # Copy companion runtime files so out-dir is a drop-in Caramel-2 / Pashmak-3 folder.
    # Skip voices.safetensors when layer depth changed (14/4 -> 16/6) so stale caches are never copied silently.
    layer_depth_changed = (extra_base > 0) or (extra_res > 0)
    copy_files = ["tokenizer.json", "vocoder.safetensors", "caramel.py", "LICENSE", "NOTICE"]
    if not layer_depth_changed:
        copy_files.append("voices.safetensors")
    else:
        print(
            f"[warn] Layer depth changed ({orig_base_n}/{orig_res_n} -> {len(model.base_lm.layers)}/{len(model.residual_lm.layers)}); "
            "skipping voices.safetensors copy — rebake voices against this exported checkpoint before inference.",
            flush=True,
        )
    for fname in copy_files:
        src = args.weights_dir / fname
        if src.exists():
            shutil.copy2(src, args.out_dir / fname)

    print(f"Exported drop-in Caramel-2 model to {args.out_dir} (model.safetensors = {out_model.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
