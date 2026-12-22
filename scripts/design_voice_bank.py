"""Build, bake, and audition Pashmak's studio-designed CC0-1.0 Persian voice bank.

Usage:
    .venv/bin/python scripts/design_voice_bank.py \
        --weights-dir outputs/serve_pashmak2_10444 \
        --out-dir outputs/voice_design
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import soundfile as sf

from nimruz_tts.voice_designer import (
    VoiceDesignSpec,
    bake_designed_voice_bank,
    default_flagship_persian_cast,
)


def _analyze_wav(y: np.ndarray, sr: int) -> Dict[str, float]:
    hop, win = int(0.02 * sr), int(0.04 * sr)
    f0s, hnrs = [], []
    min_lag, max_lag = int(sr / 360), int(sr / 65)
    for start in range(0, max(0, len(y) - win), hop):
        frame = y[start : start + win]
        if float(np.sqrt(np.mean(frame**2))) < 0.015:
            continue
        frame = frame - float(np.mean(frame))
        ac = np.correlate(frame, frame, mode="full")[win - 1 :]
        if ac[0] <= 0:
            continue
        seg = ac[min_lag:max_lag]
        lag = int(np.argmax(seg)) + min_lag
        r = float(ac[lag] / ac[0])
        hnrs.append(r)
        if r > 0.55:
            f0s.append(sr / lag)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mid = float(spec[(freqs >= 500) & (freqs < 4000)].sum()) + 1e-12
    hi = float(spec[(freqs >= 4000) & (freqs < 12000)].sum()) + 1e-12
    lo = float(spec[(freqs >= 80) & (freqs < 350)].sum()) + 1e-12
    return {
        "dur_s": round(len(y) / float(sr), 2),
        "hnr": round(float(np.median(hnrs)) if hnrs else 0.0, 3),
        "f0_hz": round(float(np.median(f0s)) if f0s else 0.0, 1),
        "hi_mid_db": round(float(10.0 * np.log10(hi / mid)), 1),
        "lo_mid_db": round(float(10.0 * np.log10(lo / mid)), 1),
    }


def build_cast_specs(cc0_dir: Path, exclude: Sequence[str] = ()) -> List[VoiceDesignSpec]:
    excl = {v.strip().lower() for v in exclude if v.strip()}
    return [s for s in default_flagship_persian_cast(cc0_dir) if s.voice_id.lower() not in excl]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake & audition Pashmak's 19-voice CC0 studio voice bank")
    parser.add_argument("--weights-dir", type=Path, default=Path("outputs/serve_pashmak2_10444"))
    parser.add_argument("--audiovae", type=Path, default=Path("weights/voxcpm2-vae/audiovae.pth"))
    parser.add_argument("--g2p-dir", type=Path, default=Path("weights/nimruz-g2p-v3"))
    parser.add_argument("--cc0-dir", type=Path, default=Path("outputs/ref_clips/hub_cc0/ref_clips"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/voice_design"))
    parser.add_argument("--exclude", type=str, default="", help="Comma-separated voice IDs to exclude")
    parser.add_argument("--bake-only", action="store_true")
    parser.add_argument("--audition-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--best-of", type=int, default=2)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    voices_path = out_dir / "voices.safetensors"
    manifest_path = out_dir / "voices.json"
    mastered_dir = out_dir / "mastered_refs"
    samples_dir = out_dir / "auditions"

    exclude_list = [x.strip() for x in args.exclude.split(",") if x.strip()]
    specs = build_cast_specs(args.cc0_dir, exclude=exclude_list)

    if not args.audition_only:
        bake_designed_voice_bank(
            specs=specs,
            weights_dir=args.weights_dir,
            audiovae_path=args.audiovae,
            out_voices_path=voices_path,
            out_manifest_path=manifest_path,
            mastered_refs_dir=mastered_dir,
            device="cpu",
        )
        if args.bake_only:
            return

    from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend
    from nimruz_tts.g2p_negara import NegaraG2P

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["voices"]
    g2p = NegaraG2P(checkpoint_dir=args.g2p_dir, device="cpu", num_beams=1)
    # Persona-tailored showcase lines (every voice introduces itself naturally in Persian!)
    base_sentence = (
        "سلام! من {fa_name} هستم؛ یکی از صداهای استودیویی مدل پشمک. "
        "امروز هوا واقعاً فوق‌العاده‌ست، <p:200> بیا یه فنجون قهوه بخوریم و درباره پروژه‌مون حرف بزنیم."
    )

    backend = MLXTTSBackend(weights_dir=args.weights_dir, voices_path=voices_path)
    samples_dir.mkdir(parents=True, exist_ok=True)

    sr = backend.sample_rate
    gap = np.zeros(int(0.65 * sr), dtype=np.float32)
    female_chunks: List[np.ndarray] = []
    male_chunks: List[np.ndarray] = []
    female_cursor = 0.0
    male_cursor = 0.0
    gap_s = len(gap) / float(sr)
    results: List[Dict[str, object]] = []

    for entry in manifest:
        vid = entry["id"]
        fa_name = entry["persian_name"]
        raw_text = base_sentence.format(fa_name=fa_name)
        phones = g2p.convert(raw_text, normalize=True, phonemize_latin=True)
        res = backend.synthesize(
            text=phones,
            voice=vid,
            style="normal",
            steps=args.steps,
            best_of=args.best_of,
            seed=args.seed,
            schedule="cosine125_180",
            master=True,
            voip_conditioning=False,
        )
        wav = res.audio.astype(np.float32)
        wav_path = samples_dir / f"{vid}.wav"
        sf.write(str(wav_path), wav, sr, subtype="PCM_24")
        stats = _analyze_wav(wav, sr)
        if entry["gender"] == "female":
            reel_start = round(female_cursor, 2)
            female_cursor += stats["dur_s"] + gap_s
            female_chunks.extend([wav, gap])
        else:
            reel_start = round(male_cursor, 2)
            male_cursor += stats["dur_s"] + gap_s
            male_chunks.extend([wav, gap])
        row = {**entry, **stats, "reel_start_s": reel_start, "wav": str(wav_path), "phones": phones}
        results.append(row)
        print(
            f"[audition] {vid:10s} ({fa_name:6s} | {entry['gender']:6s}) "
            f"@{reel_start:5.1f}s dur={stats['dur_s']:4.2f}s | HNR={stats['hnr']:.3f} | F0={stats['f0_hz']:5.1f}Hz | "
            f"Hi/Mid={stats['hi_mid_db']:+5.1f}dB | Lo/Mid={stats['lo_mid_db']:+5.1f}dB",
            flush=True,
        )

    if female_chunks:
        sf.write(str(out_dir / "showcase_female_cast.wav"), np.concatenate(female_chunks[:-1]), sr, subtype="PCM_24")
    if male_chunks:
        sf.write(str(out_dir / "showcase_male_cast.wav"), np.concatenate(male_chunks[:-1]), sr, subtype="PCM_24")
    (out_dir / "audition_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[voice-design] Audition complete! Saved {len(results)} voices to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
