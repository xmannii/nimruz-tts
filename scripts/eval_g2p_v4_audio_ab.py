"""Matched production R4 10,444 audio A/B: old G2P-v3 vs new G2P-v4 (Step 1 + Step 2 Ezafe head).

Holds model weights (`outputs/serve_pashmak2_10444`), voice cache (`voices_r4_10444.safetensors`),
seed (`42`), diffusion steps (`12`), `best_of=1`, and punctuation strictly identical.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from nimruz_tts.g2p_negara import NegaraG2P
from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend

MODEL_DIR = ROOT / "outputs" / "serve_pashmak2_10444"
VOICE_BANK = ROOT / "outputs" / "eval_p3_release" / "banks" / "voices_r4_10444.safetensors"
G2P_V3_DIR = ROOT / "weights" / "nimruz-g2p-v3"
EZAFE_HEAD = ROOT / "weights" / "nimruz-g2p-v4-ezafe" / "ezafe_head.pt"
OUT_DIR = ROOT / "outputs" / "eval_g2p_v4" / "audio_ab_v41"

# Exact pre-v4 G2P-v3 baseline outputs (captured before Step 1/2 upgrades) paired with raw text.
# Punctuation is held 100% identical between A (old v3) and B (new v4.1).
PROMPTS: List[Tuple[str, str, str]] = [
    (
        "01_ezafe_wall",
        "این دیوار بلند است. پشت این دیوار بلند یک کوچه باریک است.",
        "in divAr boland ast. poSte in divAr boland yek kuCeye bArik ast.",
    ),
    (
        "02_mixed_suffix_clock",
        "یکی از Featureهای مهم این نسخه اینه که Budgetمون رو نصف کردیم و تا ساعت 21:15 آماده می‌شه.",
        "yeki az fiCer hAye mohem in nosxe ine ke bajet mun ro nesf kardim va tA sAate bist o yek va pAnzdah daqiqe AmAde miSe.",
    ),
    (
        "03_gpu_version",
        "این مدل را روی کارت RTX 3090 با نسخه v2.4.1 اجرا کردیم.",
        "in model rA ruye kArt Ar ti iks se hezAr o navad bA nosxeye vi do momayyez CahAr momayyez yek ejrA kardim.",
    ),
    (
        "04_temp_ipv4_usd",
        "دمای اتاق -4.5°C بود و سرویس روی آدرس 192.168.1.40 با هزینه $0.75 اجرا شد.",
        "damAye otAq manfi CahAr momayyez panj si bud va servis ruye Adrese sad o navad o do sad o Sast o haSt yek Cehel bA hazineye sefr dolAr va haftAd o panj sent ejrA Sod.",
    ),
    (
        "05_ezafe_story",
        "اما امروز پژوهشگران روی حفظ پیوستگی صدا، تنفس طبیعی و تغییر درست آهنگ جمله تمرکز کرده‌اند.",
        "amA emruz paZuheSgarAn ruye hefze peyvastegiye sedA, tanaffose tabii va taqire dorost Ahang jomle tamarkoz kardeand.",
    ),
    (
        "06_homographs",
        "در باغ وحش یک ببر دیدیم و برگه بدون مهر اعتبار ندارد.",
        "dar bAqe vahS yek bebar didim va barge bedune mehr etebAr nadArad.",
    ),
]


def compute_hnr_simple(wav: np.ndarray, sr: int = 48000) -> float:
    x = wav.astype(np.float64)
    if len(x) < 2048:
        return 0.0
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = int(sr / 450)
    max_lag = int(sr / 65)
    vals = []
    for s in range(0, len(x) - frame_len, hop):
        f = x[s : s + frame_len]
        e = float(np.dot(f, f))
        if e < 1e-6:
            continue
        f = f - f.mean()
        r = np.correlate(f, f, mode="full")[frame_len - 1 :]
        if r[0] <= 1e-9:
            continue
        peak = float(np.max(r[min_lag : min(max_lag, len(r))]))
        vals.append(max(0.0, min(1.0, peak / float(r[0]))))
    return round(float(np.mean(vals)) if vals else 0.0, 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    g4 = NegaraG2P(
        checkpoint_dir=G2P_V3_DIR,
        device="cpu",
        num_beams=1,
        ezafe_head_path=EZAFE_HEAD,
    )
    raws = [p[1] for p in PROMPTS]
    v4_phones = g4.convert_batch(raws, normalize=True, phonemize_latin=True)

    print("Loading R4 10,444 MLX backend + single-baked voice bank...")
    backend = MLXTTSBackend(weights_dir=MODEL_DIR, voices_path=VOICE_BANK)
    sr = backend.sample_rate
    gap_pair = np.zeros(int(sr * 0.45), dtype=np.float32)
    gap_item = np.zeros(int(sr * 0.90), dtype=np.float32)

    voices = ["r_aram", "r_ali", "r_saba"]
    summary: Dict[str, object] = {"model": str(MODEL_DIR), "voice_bank": str(VOICE_BANK), "items": []}

    for voice in voices:
        reel_parts: List[np.ndarray] = []
        for idx, ((pid, raw, ph_v3), ph_v4) in enumerate(zip(PROMPTS, v4_phones)):
            seed = 42 + idx
            mx.random.seed(seed)
            res_v3, _ = backend.synthesize_with_patches(
                text=ph_v3, voice=voice, style="normal", steps=12, seed=seed, best_of=1
            )
            wav_v3 = res_v3.audio
            mx.random.seed(seed)
            res_v4, _ = backend.synthesize_with_patches(
                text=ph_v4, voice=voice, style="normal", steps=12, seed=seed, best_of=1
            )
            wav_v4 = res_v4.audio
            p_v3 = OUT_DIR / f"{voice}__{pid}__A_v3.wav"
            p_v4 = OUT_DIR / f"{voice}__{pid}__B_v4.wav"
            sf.write(p_v3, wav_v3, sr, subtype="PCM_24")
            sf.write(p_v4, wav_v4, sr, subtype="PCM_24")

            reel_parts.extend([wav_v3, gap_pair, wav_v4, gap_item])
            rec = {
                "voice": voice,
                "id": pid,
                "seed": seed,
                "raw": raw,
                "ph_v3": ph_v3,
                "ph_v4": ph_v4,
                "dur_v3_s": round(len(wav_v3) / sr, 2),
                "dur_v4_s": round(len(wav_v4) / sr, 2),
                "hnr_v3": compute_hnr_simple(wav_v3, sr),
                "hnr_v4": compute_hnr_simple(wav_v4, sr),
                "wav_v3": str(p_v3),
                "wav_v4": str(p_v4),
            }
            summary["items"].append(rec)
            print(f"[{voice}] {pid}: v3={rec['dur_v3_s']}s (HNR {rec['hnr_v3']}) -> v4={rec['dur_v4_s']}s (HNR {rec['hnr_v4']})")

        reel = np.concatenate(reel_parts[:-1])
        reel_path = OUT_DIR / f"AB_v3_vs_v4__{voice}.wav"
        sf.write(reel_path, reel, sr, subtype="PCM_24")
        print(f"Saved paired reel: {reel_path} ({len(reel)/sr:.2f}s)")

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Done!")


if __name__ == "__main__":
    main()
