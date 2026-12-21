"""Matched Stage 1 A/B Evaluator: R4 10,444 vs Arm A (control) vs Arm C (verified adjacent continuation).

Evaluates every model with:
  1. Freshly rebaked `r_aram` and `r_ali` KV caches from identical mastered `[R]` WAVs.
  2. Identical polished `Nimruz G2P-v3` (`phonemize_latin=True`) frontend & matched seeds.
  3. Short/medium hard suite (FA-EN code-switching, numbers/dates, Ezafe, laptop control, happy tone).
  4. Long-form 6-chunk narration (~65-80s) with identical Opening & Closing Neutral Anchor sentences,
     run BOTH stateless AND with bounded 64-patch rolling continuation (`MLXTTSBackend.synthesize_with_patches`),
     reporting Nava ASR word coverage/WER, chunk pitch/tilt std, and signed + absolute anchor treble drift separately.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nimruz_tts.api.audio import stitch_audio_chunks
from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend
from nimruz_tts.eval_bench import compute_hnr, compute_wer_cer
from nimruz_tts.g2p_negara import NegaraG2P

SR = 48000
MASTERED_REFS = {
    "r_aram": REPO_ROOT / "outputs/voice_design/mastered_refs_r/r_aram.wav",
    "r_ali": REPO_ROOT / "outputs/voice_design/mastered_refs_r/r_ali.wav",
}

SHORT_PROMPTS: List[Tuple[str, str, str]] = [
    ("01_en_tts", "normal", "دیروز داشتم روی یه مدل Text-to-Speech کار می‌کردم که بعد از پانصد training steps نتیجه‌ی خیلی خوبی گرفت."),
    ("02_en_rtx", "normal", "مدل رو روی RTX 3090 با PyTorch فاین‌تیون کردم، ولی CUDA Out of Memory داد."),
    ("04_en_suffix", "normal", "به نظرم User Experience خیلی مهم‌تر از تعداد Featureهای محصوله، و Budgetمون رو نصف کردیم."),
    ("05_en_acronyms", "normal", "این مدل با API، GPU، CPU و RAM سازگار است و زیر مجوز Apache 2.0 منتشر شده."),
    ("07_fa_money_date", "normal", "مبلغ قابل پرداخت شما ۲٬۸۹۵٬۴۵۰ تومان است و در تاریخ ۲۹ آذر ۱۴۰۵ ساعت ۱۹:۳۰ جلسه برگزار خواهد شد."),
    ("08_fa_ezafe", "normal", "رئیس جدید هیئت‌مدیره‌ی شرکت صنایع پیشرفته‌ی ایران معرفی شد و بهره‌وری زیرساخت‌های پردازش ابری بهینه‌سازی شده است."),
    ("09_fa_laptop", "normal", "با این حال، تصمیم گرفتم به جای نگرانی، یک فنجان قهوه درست کنم، لپ‌تاپم را باز کنم و کار را ادامه بدهم."),
    ("10_fa_conv_mix", "normal", "ببین، technically این کار شدنیه، ولی از نظر performance اصلاً منطقی نیست؛ نگران نباش، همه‌چیز درست می‌شه."),
    ("12_fa_happy", "happy", "آفرین! می‌دونستم که از پسش برمیای! واقعاً چه خبر فوق‌العاده‌ای!"),
]

ANCHOR_SENTENCE = (
    "امروز هوای تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک و گوش دادن به یک کتاب صوتی آرامش‌بخش به شمار می‌رود."
)

LONG_PASSAGE_CHUNKS: List[str] = [
    ANCHOR_SENTENCE,
    "در سال‌های اخیر، فناوری تبدیل متن به گفتار پیشرفت شگفت‌انگیزی کرده است. مدل‌های قدیمی معمولاً لحنی خشک و تکراری داشتند و پس از چند جمله، شنونده خیلی زود خسته می‌شد.",
    "اما امروز پژوهشگران روی حفظ پیوستگی صدا، تنفس طبیعی و تغییر درست آهنگ جمله تمرکز کرده‌اند تا روایت طولانی دقیقاً مانند یک گوینده‌ی واقعی در استودیو به گوش برسد.",
    "یکی از چالش‌های مهم در زبان فارسی، تلفظ دقیق کسره‌ی اضافه، اعداد چندرقمی و ترکیب واژه‌های علمی با جملات محاوره‌ای است که بدون درک درست بافت متن به‌سختی حل می‌شود.",
    "وقتی کیفیت ضبط مرجع بالا باشد و مدل بتواند حال‌وهوای جمله‌ی قبلی را به خاطر بسپارد، دیگر شاهد پرش ناگهانی لحن یا خفه شدن صدا در میانه‌ی داستان نخواهیم بود.",
    ANCHOR_SENTENCE,
]


def rebake_two_voices(model_dir: Path, vae_ckpt: Path) -> Path:
    """Rebake r_aram and r_ali strictly against `model_dir` weights (zero stale KV caches)."""
    import torch
    from safetensors.torch import save_file
    from nimruz_tts.model_torch import CaramelTorchModel
    from nimruz_tts.vae_encoder import AudioVAEV2Encoder
    from scripts.bake_voices import bake_voice_kv

    out_path = model_dir / "voices.safetensors"
    vae = AudioVAEV2Encoder.from_checkpoint(vae_ckpt, device="cpu")
    model = CaramelTorchModel.from_pretrained(model_dir, device="cpu", dtype=torch.float32)
    tensors: Dict[str, torch.Tensor] = {}
    for vname, wav_p in MASTERED_REFS.items():
        wav, sr = sf.read(wav_p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = resample_poly(wav, 16000, sr).astype(np.float32)
        patches = vae.encode_patches(wav)
        kv = bake_voice_kv(model, patches)
        for k, t in kv.items():
            tensors[f"{vname}.{k}"] = t.to(torch.bfloat16).contiguous()
    save_file(tensors, str(out_path))
    del model, vae
    gc.collect()
    return out_path


def estimate_f0_hz(wav: np.ndarray, sr: int = SR) -> float:
    x = wav.astype(np.float32)
    win = int(0.04 * sr)
    hop = int(0.01 * sr)
    lo, hi = int(sr / 360), int(sr / 75)
    f0s = []
    for i in range(0, len(x) - win, hop):
        seg = x[i : i + win]
        if float(np.dot(seg, seg)) < 1e-4:
            continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 0:
            continue
        sub = ac[lo:hi]
        if len(sub) == 0:
            continue
        k = int(np.argmax(sub))
        if sub[k] / ac[0] > 0.45:
            f0s.append(sr / (lo + k))
    return float(np.median(f0s)) if f0s else 0.0


def high_band_ratio_db(wav: np.ndarray, sr: int = SR) -> float:
    """Relative energy in 4-12 kHz vs 0.2-4 kHz (dB) to track high-band muffling/drift."""
    x = wav.astype(np.float64)
    if len(x) < 1024:
        return 0.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    low = spec[(freqs >= 200.0) & (freqs < 4000.0)].sum() + 1e-12
    high = spec[(freqs >= 4000.0) & (freqs <= 12000.0)].sum() + 1e-12
    return float(10.0 * np.log10(high / low))


def load_nava_asr():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    cache_root = Path.home() / ".cache/huggingface/hub/models--Nimruz--Nava/snapshots"
    snaps = sorted(cache_root.iterdir()) if cache_root.exists() else []
    model_id = str(snaps[-1]) if snaps else "Nimruz/Nava"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    asr = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        dtype=torch.float16 if device == "mps" else torch.float32,
        local_files_only=True,
    ).to(device).eval()
    return proc, asr, device


def transcribe_nava(proc, asr, device, audio: np.ndarray, sr: int = SR) -> str:
    import torch

    wav16 = resample_poly(audio.astype(np.float32), 16000, sr).astype(np.float32) if sr != 16000 else audio.astype(np.float32)
    # Chunk >28s audio into 25s windows for Whisper/Nava 30s receptive field
    win = 25 * 16000
    parts: List[str] = []
    for s in range(0, max(1, len(wav16)), win):
        seg = wav16[s : s + win]
        if len(seg) < 1600:
            continue
        feats = proc(seg, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=asr.dtype)
        with torch.no_grad():
            ids = asr.generate(feats, max_new_tokens=224, language="persian", task="transcribe")
        parts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    return " ".join(p for p in parts if p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs name:weights_dir (e.g. r4:outputs/serve_pashmak2_10444)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--g2p-dir", type=Path, default=REPO_ROOT / "weights/nimruz-g2p-v3")
    ap.add_argument("--vae-ckpt", type=Path, default=REPO_ROOT / "weights/voxcpm2-vae/audiovae.pth")
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--long-steps", type=int, default=12)
    ap.add_argument("--best-of", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-prev-patches", type=int, default=64)
    ap.add_argument("--skip-rebake", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_specs: List[Tuple[str, Path]] = []
    for item in args.models:
        name, path_s = item.split(":", 1)
        model_specs.append((name, Path(path_s)))

    # 1. Pre-phonemize all prompts identically with polished Nimruz G2P-v3 (phonemize_latin=True)
    g2p = NegaraG2P(checkpoint_dir=args.g2p_dir, device="cpu", num_beams=1)
    short_raws = [p[2] for p in SHORT_PROMPTS]
    short_phs = g2p.convert_batch(short_raws, normalize=True, phonemize_latin=True)
    long_phs = g2p.convert_batch(LONG_PASSAGE_CHUNKS, normalize=True, phonemize_latin=True)
    del g2p
    gc.collect()

    report: Dict[str, Any] = {"short": {}, "long": {}, "meta": vars(args) | {"out_dir": str(args.out_dir), "g2p_dir": str(args.g2p_dir), "vae_ckpt": str(args.vae_ckpt)}}

    for mname, mdir in model_specs:
        print(f"\n================ MODEL: {mname} ({mdir}) ================", flush=True)
        if not args.skip_rebake:
            print(f"[{mname}] Rebaking r_aram + r_ali fresh...", flush=True)
            rebake_two_voices(mdir, args.vae_ckpt)

        backend = MLXTTSBackend(weights_dir=mdir, voices_path=mdir / "voices.safetensors")
        backend.load()
        m_out = args.out_dir / mname
        m_out.mkdir(parents=True, exist_ok=True)

        # Short suite across r_aram (all 9) + r_ali (first 5)
        report["short"][mname] = {}
        for voice, subset in (("r_aram", list(range(len(SHORT_PROMPTS)))), ("r_ali", [0, 1, 2, 4, 6])):
            for idx in subset:
                pid, tone, raw = SHORT_PROMPTS[idx]
                ph = short_phs[idx]
                t0 = time.perf_counter()
                audio, sr = backend.synthesize(
                    text=ph,
                    voice=voice,
                    tone=tone,
                    steps=args.steps,
                    best_of=args.best_of,
                    seed=args.seed,
                )
                wall_s = round(time.perf_counter() - t0, 2)
                wav_p = (m_out / f"{voice}__{pid}.wav").resolve()
                sf.write(wav_p, audio, sr, subtype="PCM_24")
                report["short"][mname][f"{voice}__{pid}"] = {
                    "voice": voice,
                    "pid": pid,
                    "tone": tone,
                    "raw": raw,
                    "prompt": ph,
                    "wav": str(wav_p),
                    "wall_s": wall_s,
                    "dur_s": round(len(audio) / sr, 2),
                    "hnr": round(float(compute_hnr(audio, sr)), 3),
                    "f0_hz": round(estimate_f0_hz(audio, sr), 1),
                    "tilt_db": round(high_band_ratio_db(audio, sr), 2),
                }
                print(f"  [short] {voice}__{pid:16s} | dur={len(audio)/sr:5.2f}s | hnr={report['short'][mname][f'{voice}__{pid}']['hnr']:.3f}", flush=True)

        # Long 6-chunk narration on r_aram: stateless vs bounded 64-patch continuation
        report["long"][mname] = {}
        for mode in ("stateless", "bounded_cont"):
            chunks_audio: List[np.ndarray] = []
            chunk_metrics: List[Dict[str, Any]] = []
            prev_text: str | None = None
            prev_patches = None
            for ci, (raw_c, ph_c) in enumerate(zip(LONG_PASSAGE_CHUNKS, long_phs)):
                t0 = time.perf_counter()
                audio_c, sr, patches_c = backend.synthesize_with_patches(
                    text=ph_c,
                    voice="r_aram",
                    tone="normal",
                    steps=args.long_steps,
                    best_of=args.best_of,
                    seed=args.seed + ci,
                    prev_text=prev_text if mode == "bounded_cont" else None,
                    prev_patches=prev_patches if mode == "bounded_cont" else None,
                )
                chunks_audio.append(audio_c)
                chunk_metrics.append({
                    "chunk_idx": ci,
                    "raw": raw_c,
                    "dur_s": round(len(audio_c) / sr, 2),
                    "wall_s": round(time.perf_counter() - t0, 2),
                    "hnr": round(float(compute_hnr(audio_c, sr)), 3),
                    "f0_hz": round(estimate_f0_hz(audio_c, sr), 1),
                    "tilt_db": round(high_band_ratio_db(audio_c, sr), 2),
                    "n_patches": int(patches_c.shape[0]),
                })
                if mode == "bounded_cont":
                    if int(patches_c.shape[0]) <= args.max_prev_patches:
                        prev_text = ph_c
                        prev_patches = patches_c
                    else:
                        # Bounded cap: reset rather than feeding a mismatched truncated history
                        prev_text = None
                        prev_patches = None

            stitched = stitch_audio_chunks(chunks_audio, [240] * (len(chunks_audio) - 1), sr=SR)
            wav_long = (m_out / f"long_r_aram__{mode}.wav").resolve()
            sf.write(wav_long, stitched, SR, subtype="PCM_24")
            f0s = [c["f0_hz"] for c in chunk_metrics if c["f0_hz"] > 0]
            tilts = [c["tilt_db"] for c in chunk_metrics]
            delta_anchor = round(chunk_metrics[-1]["tilt_db"] - chunk_metrics[0]["tilt_db"], 2)
            report["long"][mname][mode] = {
                "wav": str(wav_long),
                "total_dur_s": round(len(stitched) / SR, 2),
                "mean_hnr": round(float(np.mean([c["hnr"] for c in chunk_metrics])), 3),
                "f0_std_hz": round(float(np.std(f0s)), 2) if f0s else 0.0,
                "f0_range_hz": round(float(max(f0s) - min(f0s)), 2) if f0s else 0.0,
                "tilt_std_db": round(float(np.std(tilts)), 2),
                "anchor_delta_db": delta_anchor,
                "anchor_abs_drift_db": round(abs(delta_anchor), 2),
                "chunks": chunk_metrics,
            }
            print(
                f"  [long:{mode:12s}] dur={report['long'][mname][mode]['total_dur_s']:5.1f}s | "
                f"hnr={report['long'][mname][mode]['mean_hnr']:.3f} | "
                f"f0_std={report['long'][mname][mode]['f0_std_hz']:.2f}Hz | "
                f"anchor_drift={delta_anchor:+.2f}dB (|abs|={abs(delta_anchor):.2f}dB)",
                flush=True,
            )

        backend.unload()
        del backend
        gc.collect()

    # 2. Score all generated clips with Nimruz/Nava ASR
    print("\nRunning Nimruz/Nava ASR across all generated clips...", flush=True)
    proc, asr, device = load_nava_asr()
    for mname, _ in model_specs:
        for key, row in report["short"][mname].items():
            wav, sr = sf.read(row["wav"], dtype="float32")
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = compute_wer_cer(row["raw"], hyp)
            row["nava_asr"] = hyp
            row["wer"] = round(wer, 4)
            row["cer"] = round(cer, 4)
        for mode, lrow in report["long"][mname].items():
            wav, sr = sf.read(lrow["wav"], dtype="float32")
            ref_full = " ".join(LONG_PASSAGE_CHUNKS)
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = compute_wer_cer(ref_full, hyp)
            lrow["nava_asr"] = hyp
            lrow["ref_words"] = len(ref_full.split())
            lrow["hyp_words"] = len(hyp.split())
            lrow["wer"] = round(wer, 4)
            lrow["cer"] = round(cer, 4)

    # 3. Stitch side-by-side short comparison reel for r_aram across all models
    gap_inner = np.zeros(int(0.45 * SR), dtype=np.float32)
    gap_prompt = np.zeros(int(1.0 * SR), dtype=np.float32)
    reel: List[np.ndarray] = []
    for pid, _, _ in SHORT_PROMPTS:
        for mi, (mname, _) in enumerate(model_specs):
            wav, _ = sf.read(report["short"][mname][f"r_aram__{pid}"]["wav"], dtype="float32")
            reel.append(wav)
            if mi < len(model_specs) - 1:
                reel.append(gap_inner)
        reel.append(gap_prompt)
    reel_path = (args.out_dir / "short_comparison_r_aram.wav").resolve()
    sf.write(reel_path, np.concatenate(reel), SR, subtype="PCM_24")

    out_json = args.out_dir / "report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 1 A/B report -> {out_json}")
    print(f"Saved r_aram comparison reel -> {reel_path}")


if __name__ == "__main__":
    main()
