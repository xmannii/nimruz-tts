"""Evaluation harness for the sealed 50-prompt Persian TTS benchmark.

Computes:
- Acoustic clarity (HNR) & clean-stop rate (always available locally, zero external ASR needed).
- Optional Whisper WER/CER (using mlx-whisper or faster-whisper when installed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from nimruz_tts.textnorm import normalize_for_scoring, normalize_for_tts


def _edit_distance(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def wer_cer(ref: str, hyp: str) -> Tuple[float, float]:
    r = normalize_for_scoring(ref)
    h = normalize_for_scoring(hyp)
    rw, hw = r.split(), h.split()
    wer = _edit_distance(rw, hw) / max(1, len(rw))
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    cer = _edit_distance(rc, hc) / max(1, len(rc))
    return wer, cer


def compute_hnr(wav: np.ndarray, sr: int = 48000) -> float:
    sos = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    band = signal.sosfilt(sos, wav).astype(np.float32)
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    if len(band) < win * 4:
        return 0.0
    lag_lo, lag_hi = int(sr / 400), int(sr / 65)
    n_f = (len(band) - win) // hop + 1
    frames = np.lib.stride_tricks.as_strided(band, shape=(n_f, win), strides=(band.strides[0] * hop, band.strides[0]))
    frms = np.sqrt(np.mean(frames * frames, axis=1))
    p90 = float(np.percentile(frms, 90)) + 1e-8
    voiced = frames[frms > max(0.012, 0.25 * p90)]
    if len(voiced) < 4:
        return 0.0
    v = voiced - voiced.mean(axis=1, keepdims=True)
    spec = np.fft.rfft(v, n=nfft, axis=1)
    ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)
    r_win = ac[:, lag_lo:lag_hi] / (ac[:, 0:1] + 1e-8)
    return float(np.median(r_win.max(axis=1)))


def load_prompts(path: Path) -> List[Dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_directory_with_whisper(
    rows: List[Dict],
    whisper_model: str,
    device: str = "auto",
    batch_size: int = 8,
) -> Tuple[float, float, Dict[str, Dict[str, float]]]:
    """Transcribe synthesized WAVs with Whisper / Nimruz Nava and compute Persian WER/CER."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    # Match Nimruz/Nava recommended precision: fp16 on CUDA, fp32 on MPS/CPU.
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(whisper_model)
    model = WhisperForConditionalGeneration.from_pretrained(whisper_model).to(device=dev, dtype=dtype).eval()

    wavs_16k: List[np.ndarray] = []
    for row in rows:
        wav, sr = sf.read(row["wav"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = signal.resample_poly(wav, 16000, sr).astype(np.float32)
        wavs_16k.append(wav)

    hyps: List[str] = []
    for i in range(0, len(wavs_16k), batch_size):
        batch = wavs_16k[i : i + batch_size]
        feats = processor.feature_extractor(batch, sampling_rate=16000, return_tensors="pt").input_features
        with torch.inference_mode():
            pred_ids = model.generate(
                feats.to(device=dev, dtype=dtype),
                language="fa",
                task="transcribe",
                num_beams=1,
                max_new_tokens=224,
            )
        hyps.extend(t.strip() for t in processor.batch_decode(pred_ids, skip_special_tokens=True))

    wers: List[float] = []
    cers: List[float] = []
    by_cat: Dict[str, Dict[str, List[float]]] = {}

    for row, hyp in zip(rows, hyps):
        # Normalize reference via normalize_for_tts first so digits/dates match spoken words
        ref_spoken = normalize_for_tts(row["text"])
        w, c = wer_cer(ref_spoken, hyp)
        row["asr_hyp"] = hyp
        row["wer"] = round(w, 4)
        row["cer"] = round(c, 4)
        wers.append(w)
        cers.append(c)
        cat = row["category"]
        by_cat.setdefault(cat, {"wer": [], "cer": [], "hnr": []})
        by_cat[cat]["wer"].append(w)
        by_cat[cat]["cer"].append(c)
        by_cat[cat]["hnr"].append(row["hnr"])

    cat_summary = {
        cat: {
            "count": len(vals["wer"]),
            "mean_wer": round(float(np.mean(vals["wer"])), 4),
            "mean_cer": round(float(np.mean(vals["cer"])), 4),
            "mean_hnr": round(float(np.mean(vals["hnr"])), 4),
        }
        for cat, vals in by_cat.items()
    }
    return (
        round(float(np.mean(wers)), 4) if wers else 0.0,
        round(float(np.mean(cers)), 4) if cers else 0.0,
        cat_summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sealed 50-prompt Persian TTS benchmark")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("eval/prompts_fa_50.jsonl"))
    parser.add_argument("--voice", default="caramel-2-female")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--best-of", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Run first N prompts (0 = all 50)")
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--text-mode", choices=("persian", "phoneme"), default="persian")
    parser.add_argument("--negara-dir", type=Path, default=Path("weights/negara-g2p-v7.1"))
    parser.add_argument("--no-phonemize-latin", action="store_true")
    parser.add_argument("--whisper-model", default="", help="Optional HF Whisper model ID for Persian WER/CER")
    parser.add_argument("--whisper-device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--score-only", action="store_true", help="Skip synthesis and score existing WAVs")
    args = parser.parse_args()

    prompts = load_prompts(args.prompts)
    if args.limit > 0:
        prompts = prompts[: args.limit]

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"

    if args.score_only and report_path.exists():
        summary = json.loads(report_path.read_text(encoding="utf-8"))
        rows = summary["rows"]
    else:
        g2p = None
        if args.text_mode == "phoneme":
            from nimruz_tts.g2p_negara import NegaraG2P

            g2p = NegaraG2P(checkpoint_dir=args.negara_dir, device="cpu", num_beams=1)

        sys.path.insert(0, str(args.weights_dir))
        from caramel import CaramelEngine  # noqa: E402

        engine = CaramelEngine(args.weights_dir.resolve())

        rows = []
        for item in prompts:
            if g2p is not None:
                text_in = g2p.convert(
                    item["text"], normalize=args.normalize, phonemize_latin=not args.no_phonemize_latin
                )
            else:
                text_in = normalize_for_tts(item["text"]) if args.normalize else item["text"]
            wav_path = out_dir / f"{item['id']}.wav"
            saved_path, dur, took = engine.generate(
                text_in,
                voice=args.voice,
                style=item.get("tone", "normal"),
                seed=args.seed,
                steps=args.steps,
                best_of=args.best_of,
                output=wav_path,
            )
            wav, sr = sf.read(saved_path, dtype="float32")
            hnr = compute_hnr(wav, sr)
            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "tone": item.get("tone", "normal"),
                    "text": item["text"],
                    "normalized": text_in,
                    "wav": str(saved_path),
                    "duration_s": round(dur, 3),
                    "elapsed_s": round(took, 3),
                    "hnr": round(hnr, 4),
                }
            )
            print(f"[{item['id']:16s}] dur={dur:5.2f}s took={took:5.2f}s hnr={hnr:.3f}", flush=True)

        summary = {
            "weights_dir": str(args.weights_dir.resolve()),
            "voice": args.voice,
            "text_mode": args.text_mode,
            "count": len(rows),
            "mean_hnr": round(float(np.mean([r["hnr"] for r in rows])), 4) if rows else 0.0,
            "total_audio_s": round(float(sum(r["duration_s"] for r in rows)), 3),
            "total_elapsed_s": round(float(sum(r["elapsed_s"] for r in rows)), 3),
            "mean_rtf": round(
                float(sum(r["elapsed_s"] for r in rows)) / max(1e-6, float(sum(r["duration_s"] for r in rows))), 4
            ),
            "rows": rows,
        }

    if args.whisper_model:
        mean_wer, mean_cer, by_cat = score_directory_with_whisper(
            rows, whisper_model=args.whisper_model, device=args.whisper_device
        )
        summary["whisper_model"] = args.whisper_model
        summary["mean_wer"] = mean_wer
        summary["mean_cer"] = mean_cer
        summary["by_category"] = by_cat
        print(
            f"Whisper ({args.whisper_model}): mean_WER={mean_wer:.4f} | mean_CER={mean_cer:.4f}",
            flush=True,
        )

    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report to {report_path} (mean_hnr={summary['mean_hnr']:.4f})", flush=True)


if __name__ == "__main__":
    main()
