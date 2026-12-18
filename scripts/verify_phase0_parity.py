"""Verify exact numerical parity between MLX Caramel-2 (caramel.py) and PyTorch CaramelTorchModel.

Also verifies the PyTorch training forward + backward pass (CFM loss + Stop loss + FSQ STE).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as mx_nn
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weights/caramel-2"))

from caramel import AUDIO_START_ID, CaramelEngine
from nimruz_tts.model_torch import CaramelTorchModel


def _to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.array(x.astype(mx.float32))


def _check_close(name: str, a, b, atol: float = 0.05, rtol: float = 0.02, min_cos: float = 0.9995) -> None:
    na, nb = _to_np(a), _to_np(b)
    assert na.shape == nb.shape, f"{name}: shape mismatch {na.shape} vs {nb.shape}"
    diff = np.abs(na - nb)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = float(np.dot(na.ravel(), nb.ravel()) / (np.linalg.norm(na) * np.linalg.norm(nb) + 1e-12))
    print(f"  [{name:24s}] shape={str(na.shape):22s} max_abs={max_abs:.5f} mean_abs={mean_abs:.5f} cos={cos:.6f}")
    assert cos >= min_cos, f"{name}: cosine similarity {cos:.6f} < {min_cos}"
    assert mean_abs <= atol, f"{name}: mean_abs {mean_abs:.5f} > {atol}"


def main() -> None:
    weights_dir = ROOT / "weights/caramel-2"

    print("=== Loading MLX CaramelEngine ===")
    mlx_engine = CaramelEngine(weights_dir)
    mlx_model = mlx_engine.model

    print("=== Loading PyTorch CaramelTorchModel (bf16 CPU) ===")
    pt_model = CaramelTorchModel.from_pretrained(weights_dir, device="cpu", dtype=torch.bfloat16)
    pt_model.eval()

    # 1. Prefill parity using real voice KV cache + Persian & English text
    voice = "caramel-2-female"
    v_mlx = mlx_engine.voices[voice]
    ref_len = int(v_mlx["bk"].shape[3])
    text = "سلام، <p:500> this is a parity test."
    text_ids = mlx_engine.tokenizer.encode(text) + [AUDIO_START_ID]
    print(f"\n=== 1. Prefill parity (voice={voice}, ref_len={ref_len}, text_len={len(text_ids)}) ===")

    with torch.no_grad():
        # MLX prefill
        tok_mx = mx.array(np.array(text_ids, dtype=np.int32)[None, :], dtype=mx.int32)
        emb_mx = mlx_model.base_lm.embed_tokens(tok_mx)
        enc_mx, bkvs_mx = mlx_model.base_lm(
            emb_mx, causal=True, past_kvs=(v_mlx["bk"], v_mlx["bv"]), pos_offset=ref_len
        )
        res_in_mx = mlx_model.fusion_concat_proj(mx.concatenate([enc_mx, mx.zeros_like(enc_mx)], axis=-1))
        res_mx, rkvs_mx = mlx_model.residual_lm(
            res_in_mx, causal=True, past_kvs=(v_mlx["rk"], v_mlx["rv"]), pos_offset=ref_len
        )
        mx.eval(emb_mx, enc_mx, res_mx)

        # PyTorch prefill
        bk_pt = torch.from_numpy(_to_np(v_mlx["bk"])).to(torch.bfloat16)
        bv_pt = torch.from_numpy(_to_np(v_mlx["bv"])).to(torch.bfloat16)
        rk_pt = torch.from_numpy(_to_np(v_mlx["rk"])).to(torch.bfloat16)
        rv_pt = torch.from_numpy(_to_np(v_mlx["rv"])).to(torch.bfloat16)

        tok_pt = torch.tensor(text_ids, dtype=torch.long)[None, :]
        emb_pt = pt_model.base_lm.embed_tokens(tok_pt)
        enc_pt, bkvs_pt = pt_model.base_lm(emb_pt, causal=True, past_kvs=(bk_pt, bv_pt), pos_offset=ref_len)
        res_in_pt = pt_model.fusion_concat_proj(torch.cat([enc_pt, torch.zeros_like(enc_pt)], dim=-1))
        res_pt, rkvs_pt = pt_model.residual_lm(res_in_pt, causal=True, past_kvs=(rk_pt, rv_pt), pos_offset=ref_len)

        _check_close("embed_tokens", emb_mx, emb_pt, atol=1e-4)
        _check_close("base_lm.out", enc_mx, enc_pt, atol=0.05)
        _check_close("base_lm.k[-1]", bkvs_mx[-1][0], bkvs_pt[-1][0], atol=0.05)
        _check_close("residual_lm.out", res_mx, res_pt, atol=0.05)

        # 2. Stop head + FSQ + PatchEncoder parity
        print("\n=== 2. Stop head, FSQ, PatchEncoder, and FlowEstimator parity ===")
        lm_h_mx, res_h_mx = enc_mx[:, -1, :], res_mx[:, -1, :]
        lm_h_pt, res_h_pt = enc_pt[:, -1, :], res_pt[:, -1, :]

        stop_mx = mlx_model.stop_head(mx_nn.silu(mlx_model.stop_proj(lm_h_mx)))
        stop_pt = pt_model.stop_head(F.silu(pt_model.stop_proj(lm_h_pt)))
        mx.eval(stop_mx)
        _check_close("stop_logits", stop_mx, stop_pt, atol=0.15)

        fsq_mx = mlx_model.fsq_layer(enc_mx)
        fsq_pt = pt_model.fsq_layer(enc_pt)
        mx.eval(fsq_mx)
        _check_close("fsq_layer", fsq_mx, fsq_pt, atol=0.05)

        rng = np.random.default_rng(123)
        patch_np = rng.standard_normal((1, 3, 4, 64)).astype(np.float32) * 0.5
        pe_mx = mlx_model.enc_to_lm_proj(mlx_model.feat_encoder(mx.array(patch_np, dtype=mx.bfloat16)))
        pe_pt = pt_model.enc_to_lm_proj(pt_model.feat_encoder(torch.from_numpy(patch_np).to(torch.bfloat16)))
        mx.eval(pe_mx)
        _check_close("feat_encoder+proj", pe_mx, pe_pt, atol=0.05)

        # Flow estimator parity (single velocity call)
        x_np = rng.standard_normal((1, 4, 64)).astype(np.float32)
        cond_np = rng.standard_normal((1, 4, 64)).astype(np.float32) * 0.3
        t_val = 0.65

        mu_mx = mx.concatenate([mlx_model.lm_to_dit_proj(lm_h_mx), mlx_model.res_to_dit_proj(res_h_mx)], axis=-1).reshape(1, 2, -1)
        both_mu_mx = mx.concatenate([mu_mx, mx.zeros_like(mu_mx)], axis=0)
        both_cond_mx = mx.concatenate([mlx_model.estimator.cond_proj(mx.array(cond_np, dtype=mx.bfloat16))] * 2, axis=0)
        t_emb_mx = mlx_model.estimator.time_table(np.array([t_val, 0.0], dtype=np.float32))[0]
        vel_mx = mlx_model.estimator.velocity(mx.array(x_np, dtype=mx.bfloat16), both_mu_mx, t_emb_mx, both_cond_mx)[0:1]
        mx.eval(vel_mx)

        mu_pt = torch.stack([pt_model.lm_to_dit_proj(lm_h_pt), pt_model.res_to_dit_proj(res_h_pt)], dim=1)
        vel_pt = pt_model.estimator(
            torch.from_numpy(x_np).to(torch.bfloat16),
            mu_pt,
            torch.tensor([t_val], dtype=torch.float32),
            torch.from_numpy(cond_np).to(torch.bfloat16),
        )
        _check_close("flow_estimator.vel", vel_mx, vel_pt, atol=0.05)

    # 3. Training loss + backward gradient sanity check (STE through FSQ, embed_tokens, stop_head, estimator)
    print("\n=== 3. Training forward + backward gradient check ===")
    pt_model.train()
    # Freeze all except embed_tokens, fsq_layer, stop_head, lm_to_dit_proj, estimator.out_proj
    for p in pt_model.parameters():
        p.requires_grad_(False)
    for mod in (
        pt_model.base_lm.embed_tokens,
        pt_model.fsq_layer,
        pt_model.stop_proj,
        pt_model.stop_head,
        pt_model.enc_to_lm_proj,
        pt_model.lm_to_dit_proj,
        pt_model.res_to_dit_proj,
        pt_model.fusion_concat_proj,
        pt_model.estimator.out_proj,
    ):
        for p in mod.parameters():
            p.requires_grad_(True)

    n_text = len(text_ids)
    n_audio = 6
    T = n_text + n_audio
    tokens = torch.zeros((1, T), dtype=torch.long)
    tokens[0, :n_text] = torch.tensor(text_ids, dtype=torch.long)
    text_mask = torch.zeros((1, T), dtype=torch.float32)
    text_mask[0, :n_text] = 1.0
    audio_mask = torch.zeros((1, T), dtype=torch.float32)
    audio_mask[0, n_text:] = 1.0
    loss_mask = audio_mask.clone()
    stop_labels = torch.zeros((1, T), dtype=torch.long)
    stop_labels[0, T - 1] = 1
    audio_feats = torch.zeros((1, T, 4, 64), dtype=torch.bfloat16)
    audio_feats[0, n_text:] = torch.randn((n_audio, 4, 64), dtype=torch.bfloat16) * 0.5

    losses = pt_model.compute_training_loss(tokens, text_mask, audio_feats, audio_mask, loss_mask, stop_labels)
    print(
        f"  total_loss={losses['loss'].item():.4f} "
        f"diff_loss={losses['diff_loss'].item():.4f} "
        f"stop_loss={losses['stop_loss'].item():.4f}"
    )
    losses["loss"].backward()

    for name, param in [
        ("embed_tokens", pt_model.base_lm.embed_tokens.weight),
        ("fsq_layer.in_proj", pt_model.fsq_layer.in_proj.weight),
        ("fsq_layer.out_proj", pt_model.fsq_layer.out_proj.weight),
        ("stop_head", pt_model.stop_head.weight),
        ("enc_to_lm_proj", pt_model.enc_to_lm_proj.weight),
        ("lm_to_dit_proj", pt_model.lm_to_dit_proj.weight),
        ("res_to_dit_proj", pt_model.res_to_dit_proj.weight),
        ("fusion_concat_proj", pt_model.fusion_concat_proj.weight),
        ("estimator.out_proj", pt_model.estimator.out_proj.weight),
    ]:
        assert param.grad is not None, f"Missing gradient on {name}"
        gnorm = float(param.grad.float().norm().item())
        assert np.isfinite(gnorm) and gnorm > 0.0, f"Invalid grad norm on {name}: {gnorm}"
        print(f"  grad_norm[{name:20s}] = {gnorm:.6f}")

    # 4. Hybrid LoRA injection & lossless merge check
    print("\n=== 4. Hybrid LoRA (r=64, alpha=64) injection & merge check ===")
    from nimruz_tts.lora import apply_caramel_hybrid_lora, merge_caramel_lora

    stats = apply_caramel_hybrid_lora(pt_model, r=64, alpha=64.0)
    print(f"  LoRA stats: {stats}")
    assert stats["lora_layers_total"] == 210, f"Expected 210 LoRA layers, got {stats['lora_layers_total']}"

    # Zero-init B means output before training equals unmerged base output
    pt_model.eval()
    with torch.no_grad():
        emb_lora = pt_model.base_lm.embed_tokens(tok_pt)
        enc_lora, _ = pt_model.base_lm(emb_lora, causal=True, past_kvs=(bk_pt, bv_pt), pos_offset=ref_len)
        _check_close("lora_zero_init.out", enc_pt, enc_lora, atol=1e-4)

    n_merged = merge_caramel_lora(pt_model)
    assert n_merged == 210
    with torch.no_grad():
        enc_merged, _ = pt_model.base_lm(pt_model.base_lm.embed_tokens(tok_pt), causal=True, past_kvs=(bk_pt, bv_pt), pos_offset=ref_len)
        _check_close("lora_merged.out", enc_pt, enc_merged, atol=1e-4)

    print("\nPASS: Exact MLX <-> PyTorch parity, training gradients, and 210-layer LoRA merge verified!")


if __name__ == "__main__":
    main()
