"""Verify voice KV-cache baking end-to-end with MLX CaramelEngine."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weights/caramel-2"))

from caramel import CaramelEngine
from nimruz_tts.bake_voices import bake_voices_file
from nimruz_tts.eval_bench import compute_hnr


def main() -> None:
    out_dir = ROOT / "outputs/phase0"
    ref_wav = out_dir / "stock_caramel_48k.wav"
    assert ref_wav.exists(), "Run verify_phase0_vae.py first to create stock_caramel_48k.wav"

    baked_path = out_dir / "test_voices.safetensors"
    print("=== 1. Baking reference WAV into voices.safetensors KV-cache ===")
    bake_voices_file(
        weights_dir=ROOT / "weights/caramel-2",
        audiovae_path=ROOT / "weights/voxcpm2-vae/audiovae.pth",
        voice_clips={"baked-test-female": ref_wav},
        out_path=baked_path,
        device="cpu",
    )

    # Verify exact KV-cache prefix parity at pos 0 (REF_AUDIO_START_ID=103) for both base_lm and residual_lm
    stock_sd = load_file(str(ROOT / "weights/caramel-2/voices.safetensors"))
    baked_sd = load_file(str(baked_path))

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.float().ravel(), b.float().ravel()
        return float(torch.dot(af, bf) / (af.norm() * bf.norm() + 1e-12))

    cos_bk0 = _cos(stock_sd["caramel-2-female.bk"][:, :, :, 0, :], baked_sd["baked-test-female.bk"][:, :, :, 0, :])
    cos_bv0 = _cos(stock_sd["caramel-2-female.bv"][:, :, :, 0, :], baked_sd["baked-test-female.bv"][:, :, :, 0, :])
    cos_rk0 = _cos(stock_sd["caramel-2-female.rk"][:, :, :, 0, :], baked_sd["baked-test-female.rk"][:, :, :, 0, :])
    cos_rv0 = _cos(stock_sd["caramel-2-female.rv"][:, :, :, 0, :], baked_sd["baked-test-female.rv"][:, :, :, 0, :])
    print(f"Prefix pos-0 KV parity vs stock: bk={cos_bk0:.6f}, bv={cos_bv0:.6f}, rk={cos_rk0:.6f}, rv={cos_rv0:.6f}")
    assert min(cos_bk0, cos_bv0, cos_rk0, cos_rv0) > 0.999, "Pos-0 KV cache mismatch vs stock voices.safetensors"

    # 2. Load baked voice into MLX CaramelEngine and synthesize a new sentence!
    print("\n=== 2. Synthesizing with baked voice in native MLX CaramelEngine ===")
    engine = CaramelEngine(ROOT / "weights/caramel-2")
    raw_baked = mx.load(str(baked_path))
    engine.voices["baked-test-female"] = {
        "bk": raw_baked["baked-test-female.bk"].astype(mx.bfloat16),
        "bv": raw_baked["baked-test-female.bv"].astype(mx.bfloat16),
        "rk": raw_baked["baked-test-female.rk"].astype(mx.bfloat16),
        "rv": raw_baked["baked-test-female.rv"].astype(mx.bfloat16),
        "vec": np.array(raw_baked["baked-test-female.vec"], dtype=np.float32),
    }

    out_wav = out_dir / "baked_voice_test.wav"
    _, dur, took = engine.generate(
        "Honestly, baking a brand new voice into Caramel two works cleanly!",
        voice="baked-test-female",
        style="happy",
        seed=7,
        steps=16,
        best_of=1,
        output=out_wav,
    )
    wav, sr = sf.read(out_wav, dtype="float32")
    hnr = compute_hnr(wav, sr)
    print(f"Generated {out_wav.name}: dur={dur:.2f}s took={took:.2f}s hnr={hnr:.4f}")
    assert 1.5 <= dur <= 12.0, f"Unexpected audio duration: {dur:.2f}s"
    assert hnr > 0.50, f"Low acoustic clarity HNR={hnr:.4f}"

    print("\nPASS: Voice KV-cache baking -> native MLX Caramel-2 synthesis verified!")


if __name__ == "__main__":
    main()
