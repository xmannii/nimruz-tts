"""Exact PyTorch mirror of Caramel-2 acoustic model for parity verification and training.

Matches naklecha/caramel-2 (distilled from OpenBMB VoxCPM2):
- base_lm: 14-layer MiniCPM-4 transformer (hidden=2048, ffn=3072, 16Q/2KV, LongRoPE)
- residual_lm: 4-layer transformer (no RoPE)
- feat_encoder: 12-layer PatchEncoder (hidden=1024, ffn=4096)
- feat_decoder.estimator: 12-layer LocDiT FlowEstimator (hidden=1024, ffn=4096)
- fsq_layer: BottleneckQuantizer (512d, scale=9) with Straight-Through Estimator
- stop_proj / stop_head and cross-projections

Weight names match `model.safetensors` 1:1 (unfused q/k/v and gate/up projections)
so checkpoints load and export cleanly without key remapping.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from nimruz_tts.pashmak3 import (
    ContinuousStyleEncoder,
    PASHMAK3_SPECIAL_TOKENS,
    STYLE_VECTOR_DIM,
    build_style_vector,
    compute_insertion_indices,
)


BOS_ID = 1
AUDIO_START_ID = 101
AUDIO_END_ID = 102
REF_AUDIO_START_ID = 103
REF_AUDIO_END_ID = 104
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
SPECIAL_TOKENS = {**PAUSE_TOKENS, **PASHMAK3_SPECIAL_TOKENS}


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    q_out = (qf * cos) + (_rotate_half(qf) * sin)
    k_out = (kf * cos) + (_rotate_half(kf) * sin)
    return q_out.to(dtype), k_out.to(dtype)


class RotaryTable(nn.Module):
    def __init__(
        self,
        head_dim: int,
        theta: float,
        max_pos: int,
        orig_max_pos: int,
        short_factor: List[float],
        long_factor: List[float],
        cache_len: int,
    ):
        super().__init__()
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.register_buffer("cos", torch.from_numpy(np.cos(angles) * factor).float(), persistent=False)
        self.register_buffer("sin", torch.from_numpy(np.sin(angles) * factor).float(), persistent=False)

    def slice(self, length: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[offset : offset + length], self.sin[offset : offset + length]


class RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(dtype)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(hidden, self.q_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)

        if rope is not None:
            cos, sin = rope
            q, k = _apply_rope(q, k, cos[None, None, :, :], sin[None, None, :, :])

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present = (k, v)

        # Expand GQA kv heads to match query heads
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_attn = k.repeat_interleave(rep, dim=1)
            v_attn = v.repeat_interleave(rep, dim=1)
        else:
            k_attn, v_attn = k, v

        if causal and past_kv is not None and L > 1:
            S = k_attn.shape[2]
            past_len = S - L
            # Query i (0..L-1) attends to keys 0..(past_len + i)
            q_idx = torch.arange(L, device=x.device)[:, None] + past_len
            k_idx = torch.arange(S, device=x.device)[None, :]
            attn_mask = k_idx <= q_idx
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, scale=self.scale)
        else:
            use_causal = causal and (L > 1) and (past_kv is None)
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=use_causal, scale=self.scale)

        out = out.transpose(1, 2).contiguous().view(B, L, self.q_dim)
        return self.o_proj(out), present


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps=eps)

    @torch.no_grad()
    def zero_init_residual(self, std: float = 0.02) -> None:
        """Initialize block as an exact residual identity (`y = x`) with immediate step-1 gradients."""
        for lin in (
            self.self_attn.q_proj,
            self.self_attn.k_proj,
            self.self_attn.v_proj,
            self.mlp.gate_proj,
            self.mlp.up_proj,
        ):
            nn.init.normal_(lin.weight, mean=0.0, std=std)
        nn.init.zeros_(self.self_attn.o_proj.weight)
        nn.init.zeros_(self.mlp.down_proj.weight)
        nn.init.ones_(self.input_layernorm.weight)
        nn.init.ones_(self.post_attention_layernorm.weight)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal: bool,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        block_dtype = self.input_layernorm.weight.dtype
        xb = x if x.dtype == block_dtype else x.to(block_dtype)
        h, kv = self.self_attn(self.input_layernorm(xb), rope, causal, past_kv)
        xb = xb + h
        xb = xb + self.mlp(self.post_attention_layernorm(xb))
        return (xb if xb.dtype == x.dtype else xb.to(x.dtype)), kv


class TransformerStack(nn.Module):
    def __init__(
        self,
        hidden: int,
        intermediate: int,
        layers: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        eps: float,
        vocab_size: int = 0,
        rope: Optional[RotaryTable] = None,
    ):
        super().__init__()
        self.hidden = hidden
        self.intermediate = intermediate
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.eps = eps
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        )
        self.norm = RMSNorm(hidden, eps=eps)
        self.rope = rope
        self.gradient_checkpointing = False

    def expand_zero_init(self, extra_layers: int, mode: str = "interleave") -> List[int]:
        """Insert `extra_layers` zero-initialized identity TransformerBlocks, returning their final indices."""
        if extra_layers <= 0:
            return []
        orig_layers = len(self.layers)
        ref_param = self.norm.weight
        device, dtype = ref_param.device, ref_param.dtype
        insert_indices = compute_insertion_indices(orig_layers, extra_layers, mode=mode)
        insert_set = set(insert_indices)

        old_iter = iter(list(self.layers))
        new_list: List[nn.Module] = []
        for idx in range(orig_layers + extra_layers):
            if idx in insert_set:
                blk = TransformerBlock(
                    self.hidden, self.intermediate, self.heads, self.kv_heads, self.head_dim, self.eps
                )
                blk.zero_init_residual()
                blk.to(device=device, dtype=dtype)
                new_list.append(blk)
            else:
                new_list.append(next(old_iter))
        self.layers = nn.ModuleList(new_list)
        return insert_indices

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
        past_kvs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        rope = self.rope.slice(x.shape[1], pos_offset) if self.rope is not None else None
        kvs = []
        use_ckpt = self.gradient_checkpointing and self.training and past_kvs is None
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            if use_ckpt:
                # Checkpoint block output only (past_kv unused during training)
                def _run(inp, _layer=layer):
                    out, _ = _layer(inp, rope, causal, None)
                    return out

                x = grad_checkpoint(_run, x, use_reentrant=False)
                kvs.append((None, None))
            else:
                x, kv = layer(x, rope, causal, past)
                kvs.append(kv)
        return self.norm(x), kvs


class BottleneckQuantizer(nn.Module):
    """Finite Scalar Quantization bottleneck with Straight-Through Estimator."""

    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        q = torch.round(h * self.scale) / self.scale
        # Straight-Through Estimator: exact quantized values forward, identity grad backward
        h_ste = h + (q - h).detach()
        return self.out_proj(h_ste)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, h))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(h.dtype).expand(B, T, 1, h.shape[-1])
        seq = torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1])
        out, _ = self.encoder(seq, causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(
            h,
            cfg["intermediate_size"],
            cfg["num_layers"],
            cfg["num_heads"],
            kv_heads,
            cfg["head_dim"],
            eps,
            rope=rope,
        )

    def _sin_emb(self, val: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Sinusoidal embedding matching Caramel-2/VoxCPM2 (`1000 * t`)."""
        half = self.hidden // 2
        freq = torch.exp(
            torch.arange(half, device=val.device, dtype=torch.float32) * -(math.log(10000.0) / (half - 1))
        )
        ang = 1000.0 * val.float().unsqueeze(-1) * freq[None, :]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        dt: Optional[torch.Tensor] = None,
        style_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field.

        Args:
            x: (N, P, feat_dim) noisy patch
            mu: (N, 2, hidden) [lm_to_dit_proj(lm_h), res_to_dit_proj(res_h)]
            t: (N,) flow time in [0, 1]
            cond: (N, P, feat_dim) previous audio patch condition
            dt: (N,) delta time (zeros for standard CFM, non-mean mode)
            style_emb: optional (N, hidden) continuous style conditioning added to timestep embedding
        """
        dtype = x.dtype
        if dt is None:
            dt = torch.zeros_like(t)
        t_base = self.time_mlp(self._sin_emb(t, dtype)) + self.delta_time_mlp(self._sin_emb(dt, dtype))
        if style_emb is not None:
            t_base = t_base + style_emb.to(dtype)
        t_emb = t_base.unsqueeze(1)
        cond_emb = self.cond_proj(cond)
        x_emb = self.in_proj(x)
        seq = torch.cat([mu, t_emb, cond_emb, x_emb], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, mu.shape[1] + 1 + cond_emb.shape[1] :, :])


class FeatDecoderWrapper(nn.Module):
    """Thin wrapper so state_dict keys match `feat_decoder.estimator.*` verbatim."""

    def __init__(self, estimator: FlowEstimator):
        super().__init__()
        self.estimator = estimator


class CaramelTorchModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.patch_size = int(cfg["patch_size"])
        self.feat_dim = int(cfg["feat_dim"])
        self.max_length = int(cfg["max_length"])

        b = cfg["backbone"]
        lm_rope = RotaryTable(
            b["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            self.max_length,
        )
        local_rope = RotaryTable(
            cfg["flow"]["head_dim"],
            b["rope_theta"],
            b["max_pos"],
            b["rope_orig_max_pos"],
            b["rope_short_factor"],
            b["rope_long_factor"],
            64,
        )

        self.base_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["num_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            vocab_size=b["vocab_size"],
            rope=lm_rope,
        )
        self.residual_lm = TransformerStack(
            b["hidden_size"],
            b["intermediate_size"],
            b["residual_layers"],
            b["num_heads"],
            b["num_kv_heads"],
            b["head_dim"],
            b["rms_eps"],
            rope=None if b["residual_no_rope"] else lm_rope,
        )
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, self.feat_dim)
        self.feat_decoder = FeatDecoderWrapper(
            FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, self.feat_dim)
        )
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

        p3 = cfg.get("pashmak3") or {}
        self.expanded_base_layers: List[int] = list(p3.get("expanded_base_layers", []))
        self.expanded_res_layers: List[int] = list(p3.get("expanded_res_layers", []))
        if p3.get("style_encoder"):
            sc = p3["style_encoder"]
            self.style_encoder: Optional[ContinuousStyleEncoder] = ContinuousStyleEncoder(
                style_dim=int(sc.get("style_dim", STYLE_VECTOR_DIM)),
                hidden_dim=int(sc.get("hidden_dim", 256)),
                lm_hidden=b["hidden_size"],
                dit_hidden=cfg["flow"]["hidden_size"],
            )
        else:
            self.style_encoder = None

    @property
    def estimator(self) -> FlowEstimator:
        return self.feat_decoder.estimator

    def upgrade_to_pashmak3(
        self,
        extra_base_layers: int = 2,
        extra_res_layers: int = 2,
        enable_style_encoder: bool = True,
        base_expand_mode: str = "interleave",
        res_expand_mode: str = "append",
        style_hidden_dim: int = 256,
    ) -> Dict[str, object]:
        """Surgically upgrade a Caramel-2 / Pashmak-2 model in-place with zero-init Pashmak-3 modules.

        Must be called AFTER loading base/init Pashmak-2 weights so original layers keep their exact
        weights and every new layer/projection starts at strict mathematical identity.
        """
        cfg = copy.deepcopy(self.cfg)
        b = cfg["backbone"]

        if extra_base_layers > 0:
            self.expanded_base_layers = self.base_lm.expand_zero_init(extra_base_layers, mode=base_expand_mode)
            b["num_layers"] = len(self.base_lm.layers)
        if extra_res_layers > 0:
            self.expanded_res_layers = self.residual_lm.expand_zero_init(extra_res_layers, mode=res_expand_mode)
            b["residual_layers"] = len(self.residual_lm.layers)

        if enable_style_encoder and self.style_encoder is None:
            ref_p = self.base_lm.norm.weight
            self.style_encoder = ContinuousStyleEncoder(
                style_dim=STYLE_VECTOR_DIM,
                hidden_dim=style_hidden_dim,
                lm_hidden=b["hidden_size"],
                dit_hidden=cfg["flow"]["hidden_size"],
            ).to(device=ref_p.device, dtype=ref_p.dtype)

        p3_meta = dict(cfg.get("pashmak3") or {})
        p3_meta["version"] = "3.0-2a"
        p3_meta["expanded_base_layers"] = list(self.expanded_base_layers)
        p3_meta["expanded_res_layers"] = list(self.expanded_res_layers)
        if self.style_encoder is not None:
            p3_meta["style_encoder"] = {
                "style_dim": self.style_encoder.style_dim,
                "hidden_dim": self.style_encoder.hidden_dim,
            }
        cfg["pashmak3"] = p3_meta
        self.cfg = cfg
        return {
            "num_layers": b["num_layers"],
            "residual_layers": b["residual_layers"],
            "expanded_base_layers": list(self.expanded_base_layers),
            "expanded_res_layers": list(self.expanded_res_layers),
            "style_encoder": self.style_encoder is not None,
            "total_params": sum(p.numel() for p in self.parameters()),
        }

    def save_config(self, out_path: str | Path) -> None:
        Path(out_path).write_text(json.dumps(self.cfg, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_pretrained(
        cls, weights_dir: str | Path, device: str | torch.device = "cpu", dtype: torch.dtype = torch.bfloat16
    ) -> "CaramelTorchModel":
        weights_dir = Path(weights_dir)
        cfg = json.loads((weights_dir / "config.json").read_text())
        model = cls(cfg)
        sd = load_file(str(weights_dir / "model.safetensors"))
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
        return model.to(device=device, dtype=dtype)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing on all transformer stacks (~3x lower training VRAM)."""
        self.base_lm.gradient_checkpointing = enabled
        self.residual_lm.gradient_checkpointing = enabled
        self.feat_encoder.encoder.gradient_checkpointing = enabled
        self.estimator.decoder.gradient_checkpointing = enabled

    def save_pretrained_weights(self, out_path: str | Path) -> None:
        sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in self.state_dict().items()}
        save_file(sd, str(out_path))

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        stop_labels: torch.Tensor,
        cfg_drop_rate: float = 0.1,
        stop_loss_weight: float = 1.0,
        style_vec: Optional[torch.Tensor] = None,
        style_cfg_drop_rate: float = 0.2,
    ) -> Dict[str, torch.Tensor]:
        """DDP-compatible training entry point."""
        return self.compute_training_loss(
            text_tokens=text_tokens,
            text_mask=text_mask,
            audio_feats=audio_feats,
            audio_mask=audio_mask,
            loss_mask=loss_mask,
            stop_labels=stop_labels,
            cfg_drop_rate=cfg_drop_rate,
            stop_loss_weight=stop_loss_weight,
            style_vec=style_vec,
            style_cfg_drop_rate=style_cfg_drop_rate,
        )

    def compute_training_loss(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        stop_labels: torch.Tensor,
        cfg_drop_rate: float = 0.1,
        stop_loss_weight: float = 1.0,
        style_vec: Optional[torch.Tensor] = None,
        style_cfg_drop_rate: float = 0.2,
    ) -> Dict[str, torch.Tensor]:
        """Exact VoxCPM2 / Caramel-2 / Pashmak-3 CFM + Stop-Head training forward pass.

        Sequence layout along dim 1 (length T):
            [optional ref prefix] [BOS, text..., AUDIO_START] [optional prev_audio...] [patch_0, ..., patch_{N-1}]
        - text_mask == 1 on text/special token slots; audio_mask == 1 on audio patch slots.
        - loss_mask == 1 on target audio patch slots (excluding ref-audio and continuation prefixes).
        - stop_labels == 1 on the final target audio patch, 0 elsewhere.
        """
        lm_dtype = self.base_lm.norm.weight.dtype
        enc_dtype = self.feat_encoder.in_proj.weight.dtype
        res_dtype = self.residual_lm.norm.weight.dtype
        dit_dtype = self.estimator.in_proj.weight.dtype

        text_mask_lm = text_mask.to(lm_dtype).unsqueeze(-1)
        audio_mask_lm = audio_mask.to(lm_dtype).unsqueeze(-1)
        audio_feats_enc = audio_feats.to(enc_dtype)

        feat_enc = self.feat_encoder(audio_feats_enc)
        feat_embed = self.enc_to_lm_proj(feat_enc.to(self.enc_to_lm_proj.weight.dtype)).to(lm_dtype)
        text_embed = self.base_lm.embed_tokens(text_tokens).to(lm_dtype)
        combined = text_mask_lm * text_embed + audio_mask_lm * feat_embed

        style_dit: Optional[torch.Tensor] = None
        if self.style_encoder is not None:
            B, T = text_tokens.shape
            if style_vec is None:
                default_vec = torch.tensor(
                    build_style_vector("normal", studio_cleanliness=1.0),
                    device=text_tokens.device,
                    dtype=torch.float32,
                )
                s_in = default_vec.unsqueeze(0).expand(B, -1)
            else:
                s_in = style_vec.to(device=text_tokens.device, dtype=torch.float32)
            if style_cfg_drop_rate > 0.0 and self.training:
                s_keep = (torch.rand(B, device=text_tokens.device) > style_cfg_drop_rate).to(s_in.dtype)
                s_in = s_in * s_keep[:, None]
            style_lm, style_dit = self.style_encoder(s_in)
            # Apply style_lm strictly AFTER REF_AUDIO_END_ID so baked voice KV-caches stay style-agnostic.
            has_ref_end = text_tokens == REF_AUDIO_END_ID
            any_ref = has_ref_end.any(dim=1, keepdim=True)
            after_ref = has_ref_end.to(torch.int32).cumsum(dim=1) > 0
            post_ref = torch.where(any_ref, after_ref & (~has_ref_end), torch.ones_like(after_ref))
            valid_pos = (text_mask + audio_mask) > 0.5
            style_pos = (post_ref & valid_pos).to(lm_dtype).unsqueeze(-1)
            combined = combined + style_lm.to(lm_dtype).unsqueeze(1) * style_pos

        enc_out, _ = self.base_lm(combined, causal=True)
        enc_q = self.fsq_layer(enc_out.to(self.fsq_layer.in_proj.weight.dtype)).to(lm_dtype)
        enc_out = enc_q * audio_mask_lm + enc_out * text_mask_lm
        lm_hidden = torch.cat([torch.zeros_like(enc_out[:, :1, :]), enc_out[:, :-1, :]], dim=1)

        res_cat = torch.cat([enc_out, audio_mask_lm * feat_embed], dim=-1)
        res_in = self.fusion_concat_proj(res_cat.to(self.fusion_concat_proj.weight.dtype)).to(res_dtype)
        res_out, _ = self.residual_lm(res_in, causal=True)
        res_hidden = torch.cat([torch.zeros_like(res_out[:, :1, :]), res_out[:, :-1, :]], dim=1)

        # Previous-patch acoustic condition (zero for first patch after text)
        audio_feats_dit = audio_feats.to(dit_dtype)
        feat_cond = torch.cat([torch.zeros_like(audio_feats_dit[:, :1, :, :]), audio_feats_dit[:, :-1, :, :]], dim=1)
        # Zero out cond when previous slot was not an audio patch
        prev_audio = torch.cat([torch.zeros_like(audio_mask[:, :1]), audio_mask[:, :-1]], dim=1).to(dit_dtype)
        feat_cond = feat_cond * prev_audio[:, :, None, None]

        # Select only active loss positions to avoid wasted LocDiT compute on text/padding slots
        active = loss_mask > 0.5
        if active.any():
            lm_a = lm_hidden[active]  # (N, H)
            res_a = res_hidden[active]  # (N, H)
            x1 = audio_feats_dit[active]  # (N, P, D)
            cond_a = feat_cond[active]  # (N, P, D)

            lm_dit = self.lm_to_dit_proj(lm_a.to(self.lm_to_dit_proj.weight.dtype)).to(dit_dtype)
            res_dit = self.res_to_dit_proj(res_a.to(self.res_to_dit_proj.weight.dtype)).to(dit_dtype)
            mu = torch.stack([lm_dit, res_dit], dim=1)  # (N, 2, H_dit)
            style_dit_a: Optional[torch.Tensor] = None
            if style_dit is not None:
                style_dit_exp = style_dit.to(dit_dtype).unsqueeze(1).expand(text_tokens.shape[0], text_tokens.shape[1], -1)
                style_dit_a = style_dit_exp[active]  # (N, H_dit)

            if cfg_drop_rate > 0.0 and self.training:
                keep = (torch.rand(mu.shape[0], device=mu.device) > cfg_drop_rate).to(dit_dtype)
                mu = mu * keep[:, None, None]
                if style_dit_a is not None:
                    style_dit_a = style_dit_a * keep[:, None]

            # Log-normal timestep sampling (mu=-0.4, sigma=1.0) matching VoxCPM2 UnifiedCFM
            s_t = torch.randn(x1.shape[0], device=x1.device, dtype=torch.float32) * 1.0 - 0.4
            t = torch.sigmoid(s_t)
            z = torch.randn_like(x1)
            t_v = t.to(dit_dtype)[:, None, None]
            y = (1.0 - t_v) * x1 + t_v * z
            v_tgt = z - x1

            v_pred = self.estimator(y, mu, t, cond_a, style_emb=style_dit_a)
            diff_loss = F.mse_loss(v_pred.float(), v_tgt.float())
        else:
            diff_loss = torch.zeros((), device=audio_feats.device, dtype=torch.float32)

        stop_h = F.silu(self.stop_proj(lm_hidden.to(self.stop_proj.weight.dtype)))
        stop_logits = self.stop_head(stop_h)  # (B, T, 2)
        stop_ce = F.cross_entropy(stop_logits.float().transpose(1, 2), stop_labels.long(), reduction="none")
        lm_f = loss_mask.float()
        stop_loss = (stop_ce * lm_f).sum() / lm_f.sum().clamp_min(1.0)

        total_loss = diff_loss + stop_loss_weight * stop_loss
        return {"loss": total_loss, "diff_loss": diff_loss, "stop_loss": stop_loss}
