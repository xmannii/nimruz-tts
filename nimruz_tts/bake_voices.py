"""Bake reference speaker audio clips into Caramel-2 `voices.safetensors` KV-caches.

Uses the exact VoxCPM2 / Caramel-2 reference prefix format:
    [REF_AUDIO_START_ID (103), ref_audio_patches (T_ref), REF_AUDIO_END_ID (104)]
Producing per-voice tensors:
    {name}.bk   : (14, 1, 2, T_ref + 2, 128) bfloat16
    {name}.bv   : (14, 1, 2, T_ref + 2, 128) bfloat16
    {name}.rk   : (4,  1, 2, T_ref + 2, 128) bfloat16
    {name}.rv   : (4,  1, 2, T_ref + 2, 128) bfloat16
    {name}.vec  : (64,) float32 (L2-normalized active-frame timbre vector)
"""

from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from scipy import signal

from nimruz_tts.model_torch import CaramelTorchModel, REF_AUDIO_END_ID, REF_AUDIO_START_ID
from nimruz_tts.vae_encoder import AudioVAEV2Encoder


def load_audio_16k(path: str | Path, max_seconds: float = 12.0) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(16000, sr)
        wav = signal.resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    max_samples = int(max_seconds * 16000)
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0.99:
        wav = wav * (0.95 / peak)
    return wav.astype(np.float32)


@torch.inference_mode()
def bake_single_voice(
    model: CaramelTorchModel,
    vae_encoder: AudioVAEV2Encoder,
    wav_16k: np.ndarray,
) -> Dict[str, torch.Tensor]:
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    patches = vae_encoder.encode_patches(wav_16k)  # (T_ref, 4, 64) float32
    ref_len = patches.shape[0]
    if ref_len < 4:
        raise ValueError(f"Reference clip too short ({ref_len} patches; need >= 4 patches / ~0.64s).")

    # Reference timbre vector (exact formula from caramel.py _score_candidates)
    flat = patches.reshape(-1, patches.shape[-1]).cpu().numpy().astype(np.float32)
    norms = np.linalg.norm(flat, axis=1)
    active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
    vec = active.mean(axis=0)
    vec = vec / (np.linalg.norm(vec) + 1e-8)

    # Sequence: [REF_AUDIO_START_ID, ref_patches..., REF_AUDIO_END_ID]
    T = ref_len + 2
    tokens = torch.zeros((1, T), dtype=torch.long, device=device)
    tokens[0, 0] = REF_AUDIO_START_ID
    tokens[0, -1] = REF_AUDIO_END_ID

    feats = torch.zeros((1, T, model.patch_size, model.feat_dim), dtype=dtype, device=device)
    feats[0, 1 : 1 + ref_len] = patches.to(device=device, dtype=dtype)

    text_mask = torch.zeros((1, T, 1), dtype=dtype, device=device)
    text_mask[0, 0, 0] = 1.0
    text_mask[0, -1, 0] = 1.0
    audio_mask = 1.0 - text_mask

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(feats))
    text_embed = model.base_lm.embed_tokens(tokens)
    combined = text_mask * text_embed + audio_mask * feat_embed

    enc_out, base_kvs = model.base_lm(combined, causal=True)
    enc_out_q = model.fsq_layer(enc_out) * audio_mask + enc_out * text_mask

    res_in = model.fusion_concat_proj(torch.cat([enc_out_q, audio_mask * feat_embed], dim=-1))
    _, res_kvs = model.residual_lm(res_in, causal=True)

    bk = torch.stack([kv[0] for kv in base_kvs], dim=0).to(device="cpu", dtype=torch.bfloat16).contiguous()
    bv = torch.stack([kv[1] for kv in base_kvs], dim=0).to(device="cpu", dtype=torch.bfloat16).contiguous()
    rk = torch.stack([kv[0] for kv in res_kvs], dim=0).to(device="cpu", dtype=torch.bfloat16).contiguous()
    rv = torch.stack([kv[1] for kv in res_kvs], dim=0).to(device="cpu", dtype=torch.bfloat16).contiguous()

    return {
        "bk": bk,
        "bv": bv,
        "rk": rk,
        "rv": rv,
        "vec": torch.from_numpy(vec.astype(np.float32)),
    }


def bake_voices_file(
    weights_dir: str | Path,
    audiovae_path: str | Path,
    voice_clips: Mapping[str, str | Path],
    out_path: str | Path,
    base_voices_path: str | Path | None = None,
    device: str = "cpu",
) -> None:
    model = CaramelTorchModel.from_pretrained(weights_dir, device=device, dtype=torch.bfloat16)
    model.eval()
    vae_enc = AudioVAEV2Encoder.from_checkpoint(audiovae_path, device=device)

    out_sd: Dict[str, torch.Tensor] = {}
    if base_voices_path is not None and Path(base_voices_path).exists():
        out_sd.update(load_file(str(base_voices_path)))

    for name, wav_path in voice_clips.items():
        wav_16k = load_audio_16k(wav_path)
        tensors = bake_single_voice(model, vae_enc, wav_16k)
        for suffix, tensor in tensors.items():
            out_sd[f"{name}.{suffix}"] = tensor
        print(f"Baked voice '{name}' from {wav_path} (prefix_len={tensors['bk'].shape[3]})")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_path))
    print(f"Saved {len(out_sd)} tensors to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake speaker WAV clips into Caramel-2 voices.safetensors")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--audiovae", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-existing", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--voice", action="append", required=True, help="name=path/to/clip.wav")
    args = parser.parse_args()

    clips = {}
    for spec in args.voice:
        if "=" not in spec:
            raise ValueError(f"Expected --voice name=path.wav, got {spec!r}")
        k, v = spec.split("=", 1)
        clips[k.strip()] = v.strip()

    bake_voices_file(args.weights_dir, args.audiovae, clips, args.out, args.keep_existing, device=args.device)


if __name__ == "__main__":
    main()
