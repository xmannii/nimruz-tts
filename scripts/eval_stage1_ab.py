"""Matched Stage 1 A/B Evaluator: R4 10,444 vs Arm A (control) vs Arm C (verified adjacent continuation).

Evaluates every model with:
  1. Freshly rebaked `r_aram` and `r_ali` KV caches from identical mastered `[R]` WAVs.
  2. Identical pronunciation frontend (optional --ezafe-head) and matched seeds.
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

from data.phonemize_manifests import frontend_fingerprint
from nimruz_tts.api.audio import stitch_audio_chunks
from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend
from nimruz_tts.eval_bench import compute_hnr, wer_cer
from nimruz_tts.g2p_negara import NegaraG2P

SR = 48000
MASTERED_REFS = {
    "r_aram": REPO_ROOT / "outputs/voice_design/mastered_refs_r/r_aram.wav",
    "r_ali": REPO_ROOT / "outputs/voice_design/mastered_refs_r/r_ali.wav",
    "r_saba": REPO_ROOT / "outputs/voice_design/mastered_refs_r/r_saba.wav",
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
    "امروز هوای تهران صاف و خنک است و بهترین زمان برای قدم زدن در پارک و گوش دادن به یک کتاب صوتی است."
)

# 8 single-sentence chunks (~6-9s each, ~38-58 patches <= 64) so every transition genuinely
# exercises bounded <=64-patch in-distribution continuation rather than resetting or overflowing.
LONG_PASSAGE_CHUNKS: List[str] = [
    ANCHOR_SENTENCE,
    "در سال‌های اخیر، فناوری تبدیل متن به گفتار پیشرفت شگفت‌انگیزی کرده است.",
    "مدل‌های قدیمی معمولاً لحنی خشک و تکراری داشتند و پس از چند جمله، شنونده خیلی زود خسته می‌شد.",
    "اما امروز پژوهشگران روی حفظ پیوستگی صدا، تنفس طبیعی و تغییر درست آهنگ جمله تمرکز کرده‌اند.",
    "هدف اصلی این است که روایت طولانی دقیقاً مانند یک گوینده‌ی واقعی در استودیو به گوش برسد.",
    "یکی از چالش‌های مهم در زبان فارسی، تلفظ دقیق کسره‌ی اضافه، اعداد چندرقمی و واژه‌های علمی است.",
    "وقتی کیفیت ضبط مرجع بالا باشد و مدل حال‌وهوای جمله‌ی قبلی را به خاطر بسپارد، پرش ناگهانی لحن از بین می‌رود.",
    ANCHOR_SENTENCE,
]

LONG_PASSAGE_CHUNKS_P2: List[str] = [
    "کتابخانه‌ی مرکزی شهر هر صبح ساعت هشت درهایش را به روی پژوهشگران و دانشجویان باز می‌کند.",
    "در طبقه‌ی دوم، قفسه‌های بلند تاریخ معاصر و ادبیات فارسی در سکوت کامل ردیف شده‌اند.",
    "بسیاری از نویسندگان ترجیح می‌دهند پیش از شلوغی ظهر، یادداشت‌های روزانه‌ی خود را همین‌جا بنویسند.",
    "نور ملایم آفتاب از پنجره‌های بزرگ شرقی می‌تابد و فضای سالن مطالعه را گرم و آرام نگه می‌دارد.",
    "در گوشه‌ای دیگر، گروهی از مهندسان جوان درباره طراحی سامانه‌های صوتی و پردازش زبان گفت‌وگو می‌کنند.",
    "آن‌ها می‌دانند که برای رسیدن به کیفیت استودیویی، باید هر جمله با تلفظ درست و لحنی پیوسته خوانده شود.",
    "اگر ریتم خوانش ناگهان تغییر کند یا صدای گوینده خسته به نظر برسد، تمرکز شنونده خیلی سریع از بین می‌رود.",
    "کتابخانه‌ی مرکزی شهر هر صبح ساعت هشت درهایش را به روی پژوهشگران و دانشجویان باز می‌کند.",
]

PASSAGES: Dict[str, List[str]] = {
    "p1": LONG_PASSAGE_CHUNKS,
    "p2": LONG_PASSAGE_CHUNKS_P2,
}

FAST_SHORT_INDICES_ARAM = [1, 2, 4, 6, 8]  # 02_en_rtx, 04_en_suffix, 07_fa_money_date, 09_fa_laptop, 12_fa_happy
FAST_SHORT_INDICES_ALI = [2, 4, 6]  # 04_en_suffix, 07_fa_money_date, 09_fa_laptop


def count_audio_patches(patches: np.ndarray | None, patch_size: int = 4) -> int:
    """Return actual Caramel-2 audio patch count from raw frames (1, T, 64) / (T, 64) or packed (1, P, 4, 64)."""
    if patches is None:
        return 0
    arr = np.asarray(patches)
    if arr.size == 0:
        return 0
    if arr.ndim == 4:
        return int(arr.shape[1])
    if arr.ndim == 3:
        return int(arr.shape[1] // patch_size)
    if arr.ndim == 2:
        return int(arr.shape[0] // patch_size)
    return 0


def rebake_voices(
    model_dir: Path,
    vae_ckpt: Path,
    out_path: Path,
    voices: Sequence[str] | None = None,
) -> Path:
    """Rebake mastered `[R]` voices strictly against `model_dir` weights into `out_path` (never mutates model_dir)."""
    import torch
    from safetensors.torch import save_file
    from nimruz_tts.bake_voices import bake_single_voice, load_audio_16k
    from nimruz_tts.model_torch import CaramelTorchModel
    from nimruz_tts.vae_encoder import AudioVAEV2Encoder

    target_voices = list(voices) if voices else list(MASTERED_REFS.keys())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vae = AudioVAEV2Encoder.from_checkpoint(vae_ckpt, device="cpu")
    model = CaramelTorchModel.from_pretrained(model_dir, device="cpu", dtype=torch.float32)
    tensors: Dict[str, torch.Tensor] = {}
    for vname in target_voices:
        wav_p = MASTERED_REFS[vname]
        wav_16k = load_audio_16k(wav_p)
        kv = bake_single_voice(model, vae, wav_16k)
        for k, t in kv.items():
            tensors[f"{vname}.{k}"] = t.contiguous()
    save_file(tensors, str(out_path))
    del model, vae
    gc.collect()
    return out_path


def rebake_two_voices(model_dir: Path, vae_ckpt: Path, out_path: Path) -> Path:
    """Backward-compatible wrapper rebaking all configured mastered `[R]` voices."""
    return rebake_voices(model_dir, vae_ckpt, out_path, voices=list(MASTERED_REFS.keys()))


def estimate_speech_and_pause_s(
    wav: np.ndarray,
    sr: int = SR,
    win_ms: float = 10.0,
    thresh_db: float = -38.0,
    min_pause_ms: float = 100.0,
) -> Tuple[float, float]:
    """Estimate active speaking time and interior quiet-gap time using 10 ms RMS windows (-38 dB below clip peak)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return 0.0, 0.0
    win = max(1, int(round(sr * win_ms / 1000.0)))
    n_frames = x.size // win
    if n_frames == 0:
        return round(x.size / sr, 3), 0.0
    frames = x[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(rms))
    if peak <= 1e-7:
        return 0.0, 0.0
    thr = peak * (10.0 ** (thresh_db / 20.0))
    active = rms >= thr
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return 0.0, 0.0
    first, last = int(idx[0]), int(idx[-1])
    span = active[first : last + 1]
    min_gap_frames = max(1, int(round(min_pause_ms / win_ms)))
    pause_frames = 0
    run = 0
    for is_act in span:
        if not is_act:
            run += 1
        else:
            if run >= min_gap_frames:
                pause_frames += run
            run = 0
    frame_s = win / sr
    span_s = len(span) * frame_s
    pause_s = pause_frames * frame_s
    speaking_s = max(0.0, span_s - pause_s)
    return round(speaking_s, 3), round(pause_s, 3)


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
    ap.add_argument("--ezafe-head", type=Path, help="Path to the trained Ezafe head for API parity")
    ap.add_argument("--vae-ckpt", type=Path, default=REPO_ROOT / "weights/voxcpm2-vae/audiovae.pth")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--long-steps", type=int, default=None)
    ap.add_argument("--best-of", type=int, default=None)
    ap.add_argument("--fast", action="store_true", help="Fast ~6-8 min pass: 5+3 key short prompts, best_of=1, steps=12/10, full 8-chunk long narration")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--long-voices", type=str, default="r_aram", help="Comma-separated voices for long narration (e.g. 'r_aram' or 'r_aram,r_ali')")
    ap.add_argument("--passage", choices=("p1", "p2"), default="p1", help="Long narration passage ('p1' or unseen 'p2')")
    ap.add_argument("--max-prev-patches", type=int, default=64)
    ap.add_argument("--voices-dir", type=Path, default=None, help="Shared directory for rebaked voices_<model>.safetensors across runs")
    ap.add_argument("--match-anchor-seed", action="store_true", help="Hold target seed identical on closing anchor when closing text equals opening text")
    ap.add_argument("--skip-short", action="store_true", help="Skip short prompt suite (useful when running second passage on same seed)")
    ap.add_argument("--skip-rebake", action="store_true")
    args = ap.parse_args()
    if args.steps is None:
        args.steps = 12 if args.fast else 14
    if args.long_steps is None:
        args.long_steps = 10 if args.fast else 12
    if args.best_of is None:
        args.best_of = 1 if args.fast else 2

    long_voices = [v.strip() for v in args.long_voices.split(",") if v.strip()]
    for lv in long_voices:
        if lv not in MASTERED_REFS:
            raise ValueError(f"Unknown long voice {lv!r}; expected subset of {list(MASTERED_REFS)}")
    passage_chunks = PASSAGES[args.passage]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_specs: List[Tuple[str, Path]] = []
    for item in args.models:
        name, path_s = item.split(":", 1)
        model_specs.append((name, Path(path_s)))

    # Pin the same frontend for both sides. Store its actual output so a later code change is visible.
    g2p = NegaraG2P(checkpoint_dir=args.g2p_dir, device="cpu", num_beams=1, ezafe_head_path=args.ezafe_head)
    short_raws = [p[2] for p in SHORT_PROMPTS]
    short_phs = g2p.convert_batch(short_raws, normalize=True, phonemize_latin=True)
    long_phs = g2p.convert_batch(passage_chunks, normalize=True, phonemize_latin=True)
    del g2p
    gc.collect()

    report: Dict[str, Any] = {
        "short": {},
        "long": {},
        "meta": {
            **vars(args),
            "out_dir": str(args.out_dir),
            "g2p_dir": str(args.g2p_dir),
            "ezafe_head": str(args.ezafe_head) if args.ezafe_head else None,
            "frontend_sha256": frontend_fingerprint(args.g2p_dir, args.ezafe_head, 1, True, False),
            "vae_ckpt": str(args.vae_ckpt),
            "voices_dir": str(args.voices_dir) if args.voices_dir else str(args.out_dir),
        },
    }
    voices_root = args.voices_dir or args.out_dir
    voices_root.mkdir(parents=True, exist_ok=True)

    for mname, mdir in model_specs:
        print(f"\n================ MODEL: {mname} ({mdir}) ================", flush=True)
        voices_out = voices_root / f"voices_{mname}.safetensors"
        if not voices_out.exists() and not args.skip_rebake:
            print(f"[{mname}] Rebaking {list(MASTERED_REFS)} fresh -> {voices_out}...", flush=True)
            rebake_voices(mdir, args.vae_ckpt, voices_out)
        elif voices_out.exists():
            print(f"[{mname}] Reusing freshly rebaked {voices_out}", flush=True)

        backend = MLXTTSBackend(weights_dir=mdir, voices_path=voices_out)
        m_out = args.out_dir / mname
        m_out.mkdir(parents=True, exist_ok=True)

        # Short suite across r_aram + r_ali
        aram_indices = FAST_SHORT_INDICES_ARAM if args.fast else list(range(len(SHORT_PROMPTS)))
        ali_indices = FAST_SHORT_INDICES_ALI if args.fast else [0, 1, 2, 4, 6]
        report["short"][mname] = {}
        if not args.skip_short:
            for voice, subset in (("r_aram", aram_indices), ("r_ali", ali_indices)):
                for idx in subset:
                    pid, tone, raw = SHORT_PROMPTS[idx]
                    ph = short_phs[idx]
                    wav_p = (m_out / f"{voice}__{pid}.wav").resolve()
                    if wav_p.exists():
                        audio, sr = sf.read(wav_p, dtype="float32")
                        wall_s = 0.0
                    else:
                        t0 = time.perf_counter()
                        res = backend.synthesize(
                            text=ph,
                            voice=voice,
                            style=tone,
                            steps=args.steps,
                            best_of=args.best_of,
                            seed=args.seed,
                        )
                        audio, sr = res.audio, res.sample_rate
                        wall_s = round(time.perf_counter() - t0, 2)
                        sf.write(wav_p, audio, sr, subtype="PCM_24")
                    sp_s, pa_s = estimate_speech_and_pause_s(audio, sr)
                    report["short"][mname][f"{voice}__{pid}"] = {
                        "voice": voice,
                        "pid": pid,
                        "tone": tone,
                        "raw": raw,
                        "prompt": ph,
                        "wav": str(wav_p),
                        "wall_s": wall_s,
                        "dur_s": round(len(audio) / sr, 2),
                        "speaking_s": sp_s,
                        "pause_s": pa_s,
                        "hnr": round(float(compute_hnr(audio, sr)), 3),
                        "f0_hz": round(estimate_f0_hz(audio, sr), 1),
                        "tilt_db": round(high_band_ratio_db(audio, sr), 2),
                    }
                    print(f"  [short] {voice}__{pid:16s} | dur={len(audio)/sr:5.2f}s | hnr={report['short'][mname][f'{voice}__{pid}']['hnr']:.3f}", flush=True)

        # Long 8-chunk narration across requested voices: stateless vs strictly bounded 64-patch continuation
        report["long"][mname] = {}
        multi_long = len(long_voices) > 1 or long_voices != ["r_aram"]
        for lvoice in long_voices:
            for mode in ("stateless", "bounded_cont"):
                chunks_audio: List[np.ndarray] = []
                chunk_metrics: List[Dict[str, Any]] = []
                prev_text: str | None = None
                prev_patches = None
                prev_n_patches = 0
                cont_chunks_fed = 0
                cont_resets = 0
                for ci, (raw_c, ph_c) in enumerate(zip(passage_chunks, long_phs)):
                    t0 = time.perf_counter()
                    fed_prev = prev_n_patches if (mode == "bounded_cont" and prev_patches is not None) else 0
                    if fed_prev > 0:
                        cont_chunks_fed += 1
                    is_repeated_closing = (
                        args.match_anchor_seed
                        and ci == len(passage_chunks) - 1
                        and raw_c == passage_chunks[0]
                    )
                    target_seed = args.seed if is_repeated_closing else (args.seed + ci)
                    res_c, patches_c = backend.synthesize_with_patches(
                        text=ph_c,
                        voice=lvoice,
                        style="normal",
                        steps=args.long_steps,
                        best_of=args.best_of,
                        seed=target_seed,
                        prev_text=prev_text if mode == "bounded_cont" else None,
                        prev_patches=prev_patches if mode == "bounded_cont" else None,
                    )
                    audio_c, sr = res_c.audio, res_c.sample_rate
                    n_patches_c = count_audio_patches(patches_c)
                    sp_s, pa_s = estimate_speech_and_pause_s(audio_c, sr)
                    chunks_audio.append(audio_c)
                    chunk_metrics.append({
                        "chunk_idx": ci,
                        "target_seed": target_seed,
                        "raw": raw_c,
                        "prompt": ph_c,
                        "dur_s": round(len(audio_c) / sr, 2),
                        "speaking_s": sp_s,
                        "pause_s": pa_s,
                        "wall_s": round(time.perf_counter() - t0, 2),
                        "hnr": round(float(compute_hnr(audio_c, sr)), 3),
                        "f0_hz": round(estimate_f0_hz(audio_c, sr), 1),
                        "tilt_db": round(high_band_ratio_db(audio_c, sr), 2),
                        "n_patches": n_patches_c,
                        "prev_patches_fed": fed_prev,
                    })
                    if mode == "bounded_cont":
                        if 0 < n_patches_c <= args.max_prev_patches:
                            prev_text = ph_c
                            prev_patches = patches_c
                            prev_n_patches = n_patches_c
                        else:
                            # Bounded cap: reset rather than feeding out-of-distribution >64-patch history
                            prev_text = None
                            prev_patches = None
                            prev_n_patches = 0
                            if ci < len(passage_chunks) - 1:
                                cont_resets += 1

                stitched = stitch_audio_chunks(chunks_audio, [240] * (len(chunks_audio) - 1), rate=SR)
                p_tag = f"_{args.passage}" if args.passage != "p1" else ""
                wav_long = (m_out / f"long_{lvoice}{p_tag}__{mode}.wav").resolve()
                sf.write(wav_long, stitched, SR, subtype="PCM_24")
                # Save opening & closing anchor WAVs for exact anchor-to-anchor ASR/listening comparison
                wav_open = (m_out / f"anchor_open_{lvoice}{p_tag}__{mode}.wav").resolve()
                wav_close = (m_out / f"anchor_close_{lvoice}{p_tag}__{mode}.wav").resolve()
                sf.write(wav_open, chunks_audio[0], SR, subtype="PCM_24")
                sf.write(wav_close, chunks_audio[-1], SR, subtype="PCM_24")
                f0s = [c["f0_hz"] for c in chunk_metrics if c["f0_hz"] > 0]
                tilts = [c["tilt_db"] for c in chunk_metrics]
                delta_anchor = round(chunk_metrics[-1]["tilt_db"] - chunk_metrics[0]["tilt_db"], 2)
                open_dur = chunk_metrics[0]["dur_s"]
                close_dur = chunk_metrics[-1]["dur_s"]
                open_sp = chunk_metrics[0]["speaking_s"]
                close_sp = chunk_metrics[-1]["speaking_s"]
                lkey = f"{lvoice}__{mode}" if multi_long else mode
                report["long"][mname][lkey] = {
                    "voice": lvoice,
                    "passage": args.passage,
                    "mode": mode,
                    "wav": str(wav_long),
                    "anchor_open_wav": str(wav_open),
                    "anchor_close_wav": str(wav_close),
                    "total_dur_s": round(len(stitched) / SR, 2),
                    "mean_hnr": round(float(np.mean([c["hnr"] for c in chunk_metrics])), 3),
                    "min_hnr": round(float(min(c["hnr"] for c in chunk_metrics)), 3),
                    "f0_std_hz": round(float(np.std(f0s)), 2) if f0s else 0.0,
                    "f0_range_hz": round(float(max(f0s) - min(f0s)), 2) if f0s else 0.0,
                    "tilt_std_db": round(float(np.std(tilts)), 2),
                    "anchor_delta_db": delta_anchor,
                    "anchor_abs_drift_db": round(abs(delta_anchor), 2),
                    "anchor_dur_ratio": round(close_dur / open_dur, 3) if open_dur > 0 else 0.0,
                    "anchor_speaking_ratio": round(close_sp / open_sp, 3) if open_sp > 0 else 0.0,
                    "cont_chunks_fed": cont_chunks_fed,
                    "cont_resets": cont_resets,
                    "chunks": chunk_metrics,
                }
                print(
                    f"  [long:{lvoice}:{args.passage}:{mode:12s}] dur={report['long'][mname][lkey]['total_dur_s']:5.1f}s | "
                    f"hnr={report['long'][mname][lkey]['mean_hnr']:.3f} (min={report['long'][mname][lkey]['min_hnr']:.3f}) | "
                    f"f0_std={report['long'][mname][lkey]['f0_std_hz']:.2f}Hz | "
                    f"anchor_drift={delta_anchor:+.2f}dB | pace_ratio={report['long'][mname][lkey]['anchor_speaking_ratio']:.2f}x | "
                    f"fed={cont_chunks_fed}/{len(passage_chunks)-1} resets={cont_resets}",
                    flush=True,
                )

        backend._executor.shutdown(wait=True)
        del backend
        gc.collect()

    # 2. Score all generated clips with Nimruz/Nava ASR
    print("\nRunning Nimruz/Nava ASR across all generated clips...", flush=True)
    proc, asr, device = load_nava_asr()
    for mname, _ in model_specs:
        for key, row in report["short"][mname].items():
            wav, sr = sf.read(row["wav"], dtype="float32")
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = wer_cer(row["raw"], hyp)
            row["nava_asr"] = hyp
            row["wer"] = round(wer, 4)
            row["cer"] = round(cer, 4)
        for mode, lrow in report["long"][mname].items():
            wav, sr = sf.read(lrow["wav"], dtype="float32")
            ref_full = " ".join(passage_chunks)
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = wer_cer(ref_full, hyp)
            lrow["nava_asr"] = hyp
            lrow["ref_words"] = len(ref_full.split())
            lrow["hyp_words"] = len(hyp.split())
            lrow["wer"] = round(wer, 4)
            lrow["cer"] = round(cer, 4)
            # Also score opening & closing anchor sentences individually to separate speed-up from omissions
            for tag, wkey, ref_c in (
                ("anchor_open", "anchor_open_wav", passage_chunks[0]),
                ("anchor_close", "anchor_close_wav", passage_chunks[-1]),
            ):
                awav, asr_sr = sf.read(lrow[wkey], dtype="float32")
                ahyp = transcribe_nava(proc, asr, device, awav, asr_sr)
                awer, acer = wer_cer(ref_c, ahyp)
                lrow[f"{tag}_asr"] = ahyp
                lrow[f"{tag}_wer"] = round(awer, 4)
                lrow[f"{tag}_cer"] = round(acer, 4)

    # 3. Stitch side-by-side short comparison reel for r_aram across all models
    reel_path = None
    if not args.skip_short:
        gap_inner = np.zeros(int(0.45 * SR), dtype=np.float32)
        gap_prompt = np.zeros(int(1.0 * SR), dtype=np.float32)
        reel: List[np.ndarray] = []
        reel_indices = FAST_SHORT_INDICES_ARAM if args.fast else list(range(len(SHORT_PROMPTS)))
        for idx in reel_indices:
            pid = SHORT_PROMPTS[idx][0]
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
    if reel_path is not None:
        print(f"Saved r_aram comparison reel -> {reel_path}")


if __name__ == "__main__":
    main()
