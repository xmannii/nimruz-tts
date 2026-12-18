"""Verify 16 kHz -> VoxCPM2 AudioVAE V2 encoder -> Caramel-2 48 kHz vocoder round-trip."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weights/caramel-2"))

from caramel import CaramelEngine, CaramelVocoder
from nimruz_tts.vae_encoder import AudioVAEV2Encoder


def main() -> None:
    out_dir = ROOT / "outputs/phase0"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inspect voices.safetensors structure
    voices_sd = load_file(str(ROOT / "weights/caramel-2/voices.safetensors"))
    print("=== voices.safetensors tensors ===")
    for k, v in sorted(voices_sd.items()):
        print(f"  {k:28s} shape={tuple(v.shape)} dtype={v.dtype}")

    # 2. Generate a clean 48 kHz reference clip with stock Caramel-2 MLX
    print("\n=== Running stock Caramel-2 MLX ===")
    engine = CaramelEngine(ROOT / "weights/caramel-2")
    ref_wav_path = out_dir / "stock_caramel_48k.wav"
    _, dur, took = engine.generate(
        "Hey, um... this is a quick audio round trip check.",
        voice="caramel-2-female",
        seed=42,
        steps=16,
        best_of=1,
        output=ref_wav_path,
    )
    print(f"Generated {ref_wav_path.name}: {dur:.2f}s audio in {took:.2f}s")

    # 3. Downsample 48 kHz -> 16 kHz (matching nimruz-data FLAC format)
    wav_48k, sr = sf.read(ref_wav_path, dtype="float32")
    assert sr == 48000
    wav_16k = signal.resample_poly(wav_48k, 1, 3).astype(np.float32)
    sf.write(out_dir / "input_16k.wav", wav_16k, 16000)

    # 4. Encode 16 kHz with VoxCPM2 AudioVAE V2 encoder -> (1, T_frames, 64)
    print("\n=== Encoding 16 kHz with VoxCPM2 AudioVAE V2 encoder ===")
    vae_enc = AudioVAEV2Encoder.from_checkpoint(ROOT / "weights/voxcpm2-vae/audiovae.pth", device="cpu")
    latents = vae_enc.encode_frames(wav_16k, pad_to_patch=True)
    lat_np = latents.numpy()
    print(
        f"Latents shape={lat_np.shape}, mean={lat_np.mean():.4f}, std={lat_np.std():.4f}, "
        f"min={lat_np.min():.3f}, max={lat_np.max():.3f}"
    )

    # 5. Decode latents with Caramel-2's frozen 48 kHz MLX vocoder
    print("\n=== Decoding with Caramel-2 frozen 48 kHz vocoder ===")
    cfg = json.loads((ROOT / "weights/caramel-2/config.json").read_text())
    vocoder = CaramelVocoder(ROOT / "weights/caramel-2/vocoder.safetensors", cfg["vocoder_rates"])
    recon_48k = vocoder.decode(mx.array(lat_np, dtype=mx.float32))
    recon_path = out_dir / "roundtrip_48k.wav"
    sf.write(recon_path, recon_48k, 48000)

    # Compare 16 kHz band similarity (downsample recon to 16 kHz to measure fidelity)
    recon_16k = signal.resample_poly(recon_48k, 1, 3).astype(np.float32)
    n = min(len(wav_16k), len(recon_16k))
    orig_c, rec_c = wav_16k[:n], recon_16k[:n]

    # Measure log-mel / spectral magnitude correlation + RMS energy match
    _, _, S_orig = signal.stft(orig_c, fs=16000, nperseg=512, noverlap=384)
    _, _, S_rec = signal.stft(rec_c, fs=16000, nperseg=512, noverlap=384)
    log_orig = np.log1p(np.abs(S_orig))
    log_rec = np.log1p(np.abs(S_rec))
    spec_corr = float(np.corrcoef(log_orig.ravel(), log_rec.ravel())[0, 1])
    l1_mag = float(np.mean(np.abs(log_orig - log_rec)))

    # Also check high-frequency super-resolution energy (8 kHz - 20 kHz in recon_48k)
    freqs, psd = signal.welch(recon_48k, fs=48000, nperseg=1024)
    hf_ratio = float(psd[(freqs >= 8000) & (freqs <= 20000)].sum() / (psd.sum() + 1e-12))

    print(f"Round-trip saved to {recon_path}")
    print(f"Length orig={len(wav_48k)/48000:.3f}s, recon={len(recon_48k)/48000:.3f}s")
    print(f"16 kHz log-STFT correlation: {spec_corr:.4f} (L1={l1_mag:.4f})")
    print(f"48 kHz super-resolved HF energy (8-20 kHz) ratio: {hf_ratio:.5f}")
    assert spec_corr > 0.90, f"Round-trip spectral correlation too low: {spec_corr:.4f}"
    print("\nPASS: AudioVAE V2 16 kHz -> Caramel-2 48 kHz round-trip verified!")


if __name__ == "__main__":
    main()
