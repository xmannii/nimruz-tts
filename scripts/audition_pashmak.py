"""Merge a Pashmak-1 checkpoint, bake a Persian reference voice, and synthesize 6 Persian audition clips on MLX."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nimruz_tts.eval_bench import compute_hnr
from nimruz_tts.textnorm import normalize_for_tts

AUDITION_PROMPTS = [
    ("01_greeting.wav", "normal", "سلام! خوبی؟ امروز هوا خیلی خوبه، بیا بریم یه قهوه بخوریم."),
    ("02_formal_news.wav", "normal", "پژوهشگران دانشگاه تهران موفق به طراحی سامانه هوشمندی برای پردازش گفتار فارسی شدند."),
    ("03_numbers_dates.wav", "normal", "جلسه ما در تاریخ ۱۴۰۵/۰۹/۲۶ ساعت ۱۵:۳۰ برگزار می‌شود و مبلغ آن ۱,۸۵۰,۰۰۰ تومان است."),
    ("04_pause_hesitation.wav", "thinking", "یه ثانیه صبر کن، <p:500> الان یادم اومد! کلیدها رو روی میز آشپزخونه جا گذاشتم."),
    ("05_happy_tone.wav", "happy", "چه خبر فوق‌العاده‌ای! واقعاً از ته دل برات خوشحالم!"),
    ("06_code_switch.wav", "normal", "مدل Caramel-2 روی مک‌بوک در 0.2 ثانیه اولین بخش صدا را پخش می‌کند."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Pashmak-1 checkpoint, bake Persian voice, and generate audition WAVs")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to ckpt_step_XXXXXX.safetensors")
    parser.add_argument("--model-dir", type=Path, required=True, help="Exported standalone model dir")
    parser.add_argument("--samples-dir", type=Path, required=True, help="Output folder for audition WAVs")
    parser.add_argument("--ref-wav", type=Path, default=ROOT / "outputs/ref_clips/mana_ref_01.wav")
    parser.add_argument("--best-of", type=int, default=2)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-mode", choices=("persian", "phoneme"), default="persian")
    parser.add_argument("--negara-dir", type=Path, default=ROOT / "weights/negara-g2p-v7.1")
    parser.add_argument(
        "--no-phonemize-latin",
        action="store_true",
        help="Keep raw inline English spans verbatim in phoneme mode instead of mapping to Negara phonemes",
    )
    args = parser.parse_args()

    py = sys.executable
    model_dir = args.model_dir.resolve()
    samples_dir = args.samples_dir.resolve()
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Merge LoRA -> standalone model
    print("=== 1. Merging LoRA checkpoint into standalone Caramel-2 model ===", flush=True)
    subprocess.run(
        [
            py,
            "-m",
            "train.export_mlx",
            "--weights-dir",
            str(ROOT / "weights/caramel-2"),
            "--checkpoints",
            f"{args.ckpt.resolve()}:1.0",
            "--out-dir",
            str(model_dir),
        ],
        cwd=str(ROOT),
        check=True,
    )

    # 2. Bake clean Persian reference clip into voices.safetensors (as caramel-2-female for drop-in compatibility)
    print("\n=== 2. Baking Persian reference voice into voices.safetensors ===", flush=True)
    subprocess.run(
        [
            py,
            "-m",
            "nimruz_tts.bake_voices",
            "--weights-dir",
            str(model_dir),
            "--audiovae",
            str(ROOT / "weights/voxcpm2-vae/audiovae.pth"),
            "--keep-existing",
            str(ROOT / "weights/caramel-2/voices.safetensors"),
            "--voice",
            f"caramel-2-female={args.ref_wav.resolve()}",
            "--out",
            str(model_dir / "voices.safetensors"),
        ],
        cwd=str(ROOT),
        check=True,
    )

    # 3. Synthesize 6 Persian audition clips in native Apple Silicon MLX
    print("\n=== 3. Synthesizing 6 Persian audition clips in MLX ===", flush=True)
    g2p = None
    if args.text_mode == "phoneme":
        from nimruz_tts.g2p_negara import NegaraG2P

        g2p = NegaraG2P(checkpoint_dir=args.negara_dir, device="cpu", num_beams=1)

    sys.path.insert(0, str(model_dir))
    from caramel import CaramelEngine  # noqa: E402

    eng = CaramelEngine(model_dir)
    for fname, tone, raw_text in AUDITION_PROMPTS:
        norm_text = (
            g2p.convert(raw_text, normalize=True, phonemize_latin=not args.no_phonemize_latin)
            if g2p is not None
            else normalize_for_tts(raw_text)
        )
        out_wav = samples_dir / fname
        saved, dur, took = eng.generate(
            norm_text,
            voice="caramel-2-female",
            style=tone,
            seed=args.seed,
            steps=args.steps,
            best_of=args.best_of,
            output=out_wav,
        )
        wav, sr = sf.read(saved, dtype="float32")
        hnr = compute_hnr(wav, sr)
        print(f"  {saved.name:26s} | tone={tone:8s} | dur={dur:5.2f}s | took={took:5.2f}s | HNR={hnr:.3f}", flush=True)

    print(f"\nAll 6 Persian audition clips saved to {samples_dir}", flush=True)


if __name__ == "__main__":
    main()
