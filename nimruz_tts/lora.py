"""Targeted Hybrid LoRA adapter for Caramel-2 fine-tuning and clean weight merging.

Matches the proven caramel-2-tr adaptation layout:
- LoRA (r=64, alpha=64) across all 210 linear layers in base_lm (14L x 7),
  residual_lm (4L x 7), and feat_decoder.estimator (12L x 7) = 30 * 7 = 210 layers.
- Directly unfrozen: base_lm.embed_tokens, fsq_layer (STE), stop_proj, stop_head,
  enc_to_lm_proj, lm_to_dit_proj, res_to_dit_proj, fusion_concat_proj.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nimruz_tts.model_torch import CaramelTorchModel

TARGET_LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        r: int = 64,
        alpha: float = 64.0,
        dropout: float = 0.0,
        trainable_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad_(False)

        dtype = trainable_dtype if trainable_dtype is not None else base.weight.dtype
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x.to(self.base.weight.dtype))
        xd = self.dropout(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(xd, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        w = self.base.weight.float() + (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        merged.weight.copy_(w.to(self.base.weight.dtype))
        if self.base.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def _inject_lora(
    root: nn.Module,
    target_names: Iterable[str],
    r: int,
    alpha: float,
    dropout: float,
    trainable_dtype: torch.dtype | None = None,
    skip_layer_indices: Iterable[int] = (),
) -> int:
    targets = set(target_names)
    skip_prefixes = {f"layers.{i}" for i in skip_layer_indices}
    count = 0
    for mod_name, module in list(root.named_modules()):
        if skip_prefixes and any(mod_name == p or mod_name.startswith(p + ".") for p in skip_prefixes):
            continue
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, r=r, alpha=alpha, dropout=dropout, trainable_dtype=trainable_dtype),
                )
                count += 1
    return count


def apply_caramel_hybrid_lora(
    model: CaramelTorchModel,
    r: int = 64,
    alpha: float = 64.0,
    dropout: float = 0.0,
    trainable_dtype: torch.dtype | None = None,
    full_base_lm: bool = False,
    lora_feat_encoder: bool = False,
    full_model: bool = False,
    freeze_feat_encoder: bool = False,
) -> Dict[str, int]:
    """Freeze base weights, attach LoRA (or full-FT base_lm / full 1.1B model), and unfreeze key heads/embeddings.

    Set `trainable_dtype=torch.float32` when training with FP16 GradScaler (e.g. Kaggle T4)
    or for FP32 master weights under BF16 autocast (e.g. RTX 4090).
    Set `freeze_feat_encoder=True` with `full_model=True` to keep PatchEncoder strictly frozen
    in its base dtype while full-fine-tuning `base_lm + residual_lm + LocDiT + heads`.
    """
    expanded_base = sorted(set(getattr(model, "expanded_base_layers", [])))
    expanded_res = sorted(set(getattr(model, "expanded_res_layers", [])))
    has_style_encoder = getattr(model, "style_encoder", None) is not None

    if full_model:
        feat_dtype = next(model.feat_encoder.parameters()).dtype if freeze_feat_encoder else None
        if trainable_dtype is not None:
            model.to(dtype=trainable_dtype)
        for p in model.parameters():
            p.requires_grad_(True)
        if freeze_feat_encoder:
            if feat_dtype is not None:
                model.feat_encoder.to(dtype=feat_dtype)
            for p in model.feat_encoder.parameters():
                p.requires_grad_(False)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "full_model": 1,
            "full_base_lm": 1,
            "freeze_feat_encoder": int(freeze_feat_encoder),
            "lora_layers_base_lm": 0,
            "lora_layers_residual_lm": 0,
            "lora_layers_dit": 0,
            "lora_layers_feat_encoder": 0,
            "lora_layers_total": 0,
            "expanded_base_layers": len(expanded_base),
            "expanded_res_layers": len(expanded_res),
            "has_style_encoder": int(has_style_encoder),
            "trainable_params": trainable,
            "total_params": total,
        }

    for p in model.parameters():
        p.requires_grad_(False)

    if full_base_lm:
        n_base = 0
        if trainable_dtype is not None:
            model.base_lm.to(dtype=trainable_dtype)
        for p in model.base_lm.parameters():
            p.requires_grad_(True)
    else:
        n_base = _inject_lora(
            model.base_lm,
            TARGET_LINEAR_NAMES,
            r=r,
            alpha=alpha,
            dropout=dropout,
            trainable_dtype=trainable_dtype,
            skip_layer_indices=expanded_base,
        )
        for idx in expanded_base:
            blk = model.base_lm.layers[idx]
            if trainable_dtype is not None:
                blk.to(dtype=trainable_dtype)
            for p in blk.parameters():
                p.requires_grad_(True)

    n_res = _inject_lora(
        model.residual_lm,
        TARGET_LINEAR_NAMES,
        r=r,
        alpha=alpha,
        dropout=dropout,
        trainable_dtype=trainable_dtype,
        skip_layer_indices=expanded_res,
    )
    for idx in expanded_res:
        blk = model.residual_lm.layers[idx]
        if trainable_dtype is not None:
            blk.to(dtype=trainable_dtype)
        for p in blk.parameters():
            p.requires_grad_(True)

    n_dit = _inject_lora(model.estimator.decoder, TARGET_LINEAR_NAMES, r=r, alpha=alpha, dropout=dropout, trainable_dtype=trainable_dtype)
    n_enc = (
        _inject_lora(model.feat_encoder, TARGET_LINEAR_NAMES, r=r, alpha=alpha, dropout=dropout, trainable_dtype=trainable_dtype)
        if lora_feat_encoder
        else 0
    )

    unfrozen_modules = [
        model.base_lm.embed_tokens,
        model.fsq_layer,
        model.stop_proj,
        model.stop_head,
        model.enc_to_lm_proj,
        model.lm_to_dit_proj,
        model.res_to_dit_proj,
        model.fusion_concat_proj,
    ]
    if model.style_encoder is not None:
        unfrozen_modules.append(model.style_encoder)
    for mod in unfrozen_modules:
        if trainable_dtype is not None:
            mod.to(dtype=trainable_dtype)
        for p in mod.parameters():
            p.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "full_model": 0,
        "full_base_lm": int(full_base_lm),
        "lora_layers_base_lm": n_base,
        "lora_layers_residual_lm": n_res,
        "lora_layers_dit": n_dit,
        "lora_layers_feat_encoder": n_enc,
        "lora_layers_total": n_base + n_res + n_dit + n_enc,
        "expanded_base_layers": len(expanded_base),
        "expanded_res_layers": len(expanded_res),
        "has_style_encoder": int(has_style_encoder),
        "trainable_params": trainable,
        "total_params": total,
    }


def extract_trainable_state_dict(model: nn.Module, save_dtype: torch.dtype = torch.bfloat16) -> Dict[str, torch.Tensor]:
    """Return only trainable parameters (~445 MB in bf16) for fast Hub checkpointing."""
    return {
        name: param.detach().to(device="cpu", dtype=save_dtype).contiguous()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_trainable_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]) -> int:
    """Load saved trainable parameters back into a LoRA-wrapped model."""
    named = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        for name, tensor in state.items():
            if name not in named:
                raise KeyError(f"Checkpoint parameter {name!r} not found in model")
            p = named[name]
            p.copy_(tensor.to(device=p.device, dtype=p.dtype))
            loaded += 1
    return loaded


@torch.no_grad()
def apply_init_checkpoint(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    lora_r: int = 64,
    lora_alpha: float = 64.0,
) -> Tuple[int, int]:
    """Warm-start `model` from a prior checkpoint, auto-merging LoRA pairs into plain Linear weights when upgrading to `--full-model`.

    Returns `(direct_loaded, lora_merged)`.
    """
    named = dict(model.named_parameters())
    direct_loaded = 0
    lora_pairs: Dict[str, Dict[str, torch.Tensor]] = {}

    for name, tensor in state.items():
        if name in named:
            p = named[name]
            p.copy_(tensor.to(device=p.device, dtype=p.dtype))
            direct_loaded += 1
        elif name.endswith(".lora_A"):
            lora_pairs.setdefault(name[: -len(".lora_A")], {})["A"] = tensor
        elif name.endswith(".lora_B"):
            lora_pairs.setdefault(name[: -len(".lora_B")], {})["B"] = tensor
        else:
            raise KeyError(f"Init checkpoint parameter {name!r} not found in target model")

    lora_merged = 0
    for prefix, ab in lora_pairs.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Incomplete LoRA pair for {prefix!r} in init checkpoint")
        # Target weight may be plain `<prefix>.weight` (full_model) or `<prefix>.base.weight` (LoRA)
        w_key = f"{prefix}.weight" if f"{prefix}.weight" in named else f"{prefix}.base.weight"
        if w_key not in named:
            raise KeyError(f"Cannot merge LoRA {prefix!r}: neither {prefix}.weight nor {prefix}.base.weight exists")
        A = ab["A"].float()
        B = ab["B"].float()
        inferred_r = int(A.shape[0])
        scaling = float(lora_alpha) / float(inferred_r if inferred_r > 0 else lora_r)
        p = named[w_key]
        delta = (B @ A) * scaling
        p.copy_((p.float() + delta.to(device=p.device)).to(dtype=p.dtype))
        lora_merged += 1

    return direct_loaded, lora_merged


@torch.no_grad()
def merge_caramel_lora(model: CaramelTorchModel) -> int:
    """Replace every LoRALinear in-place with a merged nn.Linear for standalone safetensors export."""
    merged = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merged_linear())
                merged += 1
    return merged
