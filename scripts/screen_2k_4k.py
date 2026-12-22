"""Targeted Step 2,000 & Step 4,000 screen on exact reproducible failure cases + controls.

Tests ONLY the 6 long narrations + 2 short prompts where `main_9000` diverged from `r4_10444`:
  1. p1_s42: r_aram bounded_cont (Aram noise/pace regression case)
  2. p1_s42: r_saba bounded_cont (Saba WER/rushing regression case)
  3. p1_s42: r_ali  bounded_cont (Control: Ali drift/clarity win case)
  4. p2_s43: r_aram stateless & bounded_cont (Aram Story #2 opener/cont min-HNR case)
  5. p2_s43: r_saba bounded_cont (Saba Story #2 WER/drift case)
  6. p1_s43 short: r_aram 04_en_suffix & 12_fa_happy (Seed 43 short control)

All runs use exact matched seeds, --match-anchor-seed, long_steps=10, short_steps=12,
best_of=1, max_prev_patches=64, shared freshly rebaked voice banks, and identical
Nimruz G2P-v3 (`phonemize_latin=True`) so every number is 100% comparable to
`outputs/eval_p3_release/{p1_s42,p1_s43,p2_s43}/report.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nimruz_tts.api.audio import stitch_audio_chunks
from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend
from nimruz_tts.eval_bench import compute_hnr, wer_cer
from nimruz_tts.g2p_negara import NegaraG2P
from scripts.eval_stage1_ab import (
    PASSAGES,
    SHORT_PROMPTS,
    SR,
    count_audio_patches,
    estimate_f0_hz,
    estimate_speech_and_pause_s,
    high_band_ratio_db,
    load_nava_asr,
    rebake_voices,
    transcribe_nava,
)

# (case_id, cell_name, passage, seed, voice, mode)
LONG_CASES: List[Tuple[str, str, str, int, str, str]] = [
    ("p1_s42__r_aram__bounded_cont", "p1_s42", "p1", 42, "r_aram", "bounded_cont"),
    ("p1_s42__r_saba__bounded_cont", "p1_s42", "p1", 42, "r_saba", "bounded_cont"),
    ("p1_s42__r_ali__bounded_cont", "p1_s42", "p1", 42, "r_ali", "bounded_cont"),
    ("p2_s43__r_aram__stateless", "p2_s43", "p2", 43, "r_aram", "stateless"),
    ("p2_s43__r_aram__bounded_cont", "p2_s43", "p2", 43, "r_aram", "bounded_cont"),
    ("p2_s43__r_saba__bounded_cont", "p2_s43", "p2", 43, "r_saba", "bounded_cont"),
]

# (case_id, cell_name, seed, voice, prompt_id)
SHORT_CASES: List[Tuple[str, str, int, str, str]] = [
    ("p1_s43__r_aram__04_en_suffix", "p1_s43", 43, "r_aram", "04_en_suffix"),
    ("p1_s43__r_aram__12_fa_happy", "p1_s43", 43, "r_aram", "12_fa_happy"),
]


def run_long_case(
    backend: MLXTTSBackend,
    passage_chunks: List[str],
    passage_phs: List[str],
    voice: str,
    mode: str,
    seed: int,
    steps: int,
    max_prev_patches: int,
    out_dir: Path,
    case_id: str,
) -> Dict[str, Any]:
    chunks_audio: List[np.ndarray] = []
    chunk_metrics: List[Dict[str, Any]] = []
    prev_text: str | None = None
    prev_patches = None
    prev_n_patches = 0
    cont_chunks_fed = 0
    cont_resets = 0

    for ci, (raw_c, ph_c) in enumerate(zip(passage_chunks, passage_phs)):
        t0 = time.perf_counter()
        fed_prev = prev_n_patches if (mode == "bounded_cont" and prev_patches is not None) else 0
        if fed_prev > 0:
            cont_chunks_fed += 1
        is_repeated_closing = ci == len(passage_chunks) - 1 and raw_c == passage_chunks[0]
        target_seed = seed if is_repeated_closing else (seed + ci)
        res_c, patches_c = backend.synthesize_with_patches(
            text=ph_c,
            voice=voice,
            style="normal",
            steps=steps,
            best_of=1,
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
            if 0 < n_patches_c <= max_prev_patches:
                prev_text = ph_c
                prev_patches = patches_c
                prev_n_patches = n_patches_c
            else:
                prev_text = None
                prev_patches = None
                prev_n_patches = 0
                if ci < len(passage_chunks) - 1:
                    cont_resets += 1

    stitched = stitch_audio_chunks(chunks_audio, [240] * (len(chunks_audio) - 1), rate=SR)
    wav_long = (out_dir / f"{case_id}.wav").resolve()
    wav_open = (out_dir / f"{case_id}__open.wav").resolve()
    wav_close = (out_dir / f"{case_id}__close.wav").resolve()
    sf.write(wav_long, stitched, SR, subtype="PCM_24")
    sf.write(wav_open, chunks_audio[0], SR, subtype="PCM_24")
    sf.write(wav_close, chunks_audio[-1], SR, subtype="PCM_24")

    f0s = [c["f0_hz"] for c in chunk_metrics if c["f0_hz"] > 0]
    tilts = [c["tilt_db"] for c in chunk_metrics]
    delta_anchor = round(chunk_metrics[-1]["tilt_db"] - chunk_metrics[0]["tilt_db"], 2)
    open_dur, close_dur = chunk_metrics[0]["dur_s"], chunk_metrics[-1]["dur_s"]
    open_sp, close_sp = chunk_metrics[0]["speaking_s"], chunk_metrics[-1]["speaking_s"]
    return {
        "voice": voice,
        "mode": mode,
        "wav": str(wav_long),
        "anchor_open_wav": str(wav_open),
        "anchor_close_wav": str(wav_close),
        "total_dur_s": round(len(stitched) / SR, 2),
        "mean_hnr": round(float(np.mean([c["hnr"] for c in chunk_metrics])), 3),
        "min_hnr": round(float(min(c["hnr"] for c in chunk_metrics)), 3),
        "f0_std_hz": round(float(np.std(f0s)), 2) if f0s else 0.0,
        "tilt_std_db": round(float(np.std(tilts)), 2),
        "anchor_delta_db": delta_anchor,
        "anchor_abs_drift_db": round(abs(delta_anchor), 2),
        "anchor_dur_ratio": round(close_dur / open_dur, 3) if open_dur > 0 else 0.0,
        "anchor_speaking_ratio": round(close_sp / open_sp, 3) if open_sp > 0 else 0.0,
        "cont_chunks_fed": cont_chunks_fed,
        "cont_resets": cont_resets,
        "chunks": chunk_metrics,
    }


def load_baselines(release_dir: Path) -> Dict[str, Dict[str, Any]]:
    baselines: Dict[str, Dict[str, Any]] = {"long": {}, "short": {}}
    loaded: Dict[str, Any] = {}
    for cell in ("p1_s42", "p1_s43", "p2_s43"):
        p = release_dir / cell / "report.json"
        if p.exists():
            loaded[cell] = json.loads(p.read_text(encoding="utf-8"))
    for case_id, cell, _, _, voice, mode in LONG_CASES:
        baselines["long"][case_id] = {}
        rep = loaded.get(cell, {})
        for mname in ("r4_10444", "main_9000"):
            lrow = rep.get("long", {}).get(mname, {}).get(f"{voice}__{mode}")
            if lrow:
                baselines["long"][case_id][mname] = lrow
    for case_id, cell, _, voice, pid in SHORT_CASES:
        baselines["short"][case_id] = {}
        rep = loaded.get(cell, {})
        for mname in ("r4_10444", "main_9000"):
            srow = rep.get("short", {}).get(mname, {}).get(f"{voice}__{pid}")
            if srow:
                baselines["short"][case_id][mname] = srow
    return baselines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="Pairs name:weights_dir")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/eval_p3_release/screen_2k_4k")
    ap.add_argument("--voices-dir", type=Path, default=REPO_ROOT / "outputs/eval_p3_release/banks")
    ap.add_argument("--release-dir", type=Path, default=REPO_ROOT / "outputs/eval_p3_release")
    ap.add_argument("--g2p-dir", type=Path, default=REPO_ROOT / "weights/nimruz-g2p-v3")
    ap.add_argument("--vae-ckpt", type=Path, default=REPO_ROOT / "weights/voxcpm2-vae/audiovae.pth")
    ap.add_argument("--short-steps", type=int, default=12)
    ap.add_argument("--long-steps", type=int, default=10)
    ap.add_argument("--max-prev-patches", type=int, default=64)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.voices_dir.mkdir(parents=True, exist_ok=True)

    model_specs: List[Tuple[str, Path]] = []
    for item in args.models:
        name, path_s = item.split(":", 1)
        model_specs.append((name, Path(path_s)))

    # Pre-phonemize p1, p2, and short prompts identically with Nimruz G2P-v3
    g2p = NegaraG2P(checkpoint_dir=args.g2p_dir, device="cpu", num_beams=1)
    phs_by_passage = {
        pname: g2p.convert_batch(chunks, normalize=True, phonemize_latin=True)
        for pname, chunks in PASSAGES.items()
    }
    short_lookup = {pid: (tone, raw) for pid, tone, raw in SHORT_PROMPTS}
    needed_pids = sorted({pid for _, _, _, _, pid in SHORT_CASES})
    short_phs = dict(
        zip(
            needed_pids,
            g2p.convert_batch([short_lookup[p][1] for p in needed_pids], normalize=True, phonemize_latin=True),
        )
    )
    del g2p
    gc.collect()

    results: Dict[str, Any] = {"long": {}, "short": {}}
    for mname, mdir in model_specs:
        print(f"\n================ SCREEN MODEL: {mname} ({mdir}) ================", flush=True)
        voices_out = args.voices_dir / f"voices_{mname}.safetensors"
        if not voices_out.exists():
            print(f"[{mname}] Rebaking r_aram, r_ali, r_saba -> {voices_out}...", flush=True)
            rebake_voices(mdir, args.vae_ckpt, voices_out)
        else:
            print(f"[{mname}] Reusing baked voices -> {voices_out}", flush=True)

        backend = MLXTTSBackend(weights_dir=mdir, voices_path=voices_out)
        m_out = args.out_dir / mname
        m_out.mkdir(parents=True, exist_ok=True)
        results["long"][mname] = {}
        results["short"][mname] = {}

        for case_id, _, passage, seed, voice, mode in LONG_CASES:
            row = run_long_case(
                backend=backend,
                passage_chunks=PASSAGES[passage],
                passage_phs=phs_by_passage[passage],
                voice=voice,
                mode=mode,
                seed=seed,
                steps=args.long_steps,
                max_prev_patches=args.max_prev_patches,
                out_dir=m_out,
                case_id=case_id,
            )
            results["long"][mname][case_id] = row
            print(
                f"  [long] {case_id:32s} | dur={row['total_dur_s']:5.1f}s | "
                f"hnr={row['mean_hnr']:.3f} (min={row['min_hnr']:.3f}) | "
                f"f0_std={row['f0_std_hz']:5.2f}Hz | drift={row['anchor_delta_db']:+.2f}dB | "
                f"pace={row['anchor_speaking_ratio']:.2f}x",
                flush=True,
            )

        for case_id, _, seed, voice, pid in SHORT_CASES:
            tone, raw = short_lookup[pid]
            ph = short_phs[pid]
            t0 = time.perf_counter()
            res = backend.synthesize(
                text=ph,
                voice=voice,
                style=tone,
                steps=args.short_steps,
                best_of=1,
                seed=seed,
            )
            audio, sr = res.audio, res.sample_rate
            wav_p = (m_out / f"{case_id}.wav").resolve()
            sf.write(wav_p, audio, sr, subtype="PCM_24")
            sp_s, pa_s = estimate_speech_and_pause_s(audio, sr)
            srow = {
                "voice": voice,
                "pid": pid,
                "tone": tone,
                "raw": raw,
                "prompt": ph,
                "wav": str(wav_p),
                "wall_s": round(time.perf_counter() - t0, 2),
                "dur_s": round(len(audio) / sr, 2),
                "speaking_s": sp_s,
                "pause_s": pa_s,
                "hnr": round(float(compute_hnr(audio, sr)), 3),
                "f0_hz": round(estimate_f0_hz(audio, sr), 1),
                "tilt_db": round(high_band_ratio_db(audio, sr), 2),
            }
            results["short"][mname][case_id] = srow
            print(
                f"  [short] {case_id:31s} | dur={srow['dur_s']:5.2f}s | hnr={srow['hnr']:.3f}",
                flush=True,
            )

        backend._executor.shutdown(wait=True)
        del backend
        gc.collect()

    print("\nRunning Nimruz/Nava ASR across screened clips...", flush=True)
    proc, asr, device = load_nava_asr()
    for mname, _ in model_specs:
        for case_id, _, passage, _, _, _ in LONG_CASES:
            lrow = results["long"][mname][case_id]
            wav, sr = sf.read(lrow["wav"], dtype="float32")
            ref_full = " ".join(PASSAGES[passage])
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = wer_cer(ref_full, hyp)
            lrow["nava_asr"] = hyp
            lrow["wer"] = round(wer, 4)
            lrow["cer"] = round(cer, 4)
        for case_id, _, _, _, _ in SHORT_CASES:
            srow = results["short"][mname][case_id]
            wav, sr = sf.read(srow["wav"], dtype="float32")
            hyp = transcribe_nava(proc, asr, device, wav, sr)
            wer, cer = wer_cer(srow["raw"], hyp)
            srow["nava_asr"] = hyp
            srow["wer"] = round(wer, 4)
            srow["cer"] = round(cer, 4)

    baselines = load_baselines(args.release_dir)
    all_models = ["r4_10444"] + [m for m, _ in model_specs] + ["main_9000"]

    print("\n================ SIDE-BY-SIDE LONG SCREEN ================")
    for case_id, _, _, _, _, _ in LONG_CASES:
        print(f"\n--- {case_id} ---")
        for m in all_models:
            row = (
                baselines["long"].get(case_id, {}).get(m)
                if m in ("r4_10444", "main_9000")
                else results["long"].get(m, {}).get(case_id)
            )
            if not row:
                continue
            print(
                f"  {m:10s} | HNR={row['mean_hnr']:.3f} (min={row['min_hnr']:.3f}) | "
                f"WER={row.get('wer', 0)*100:5.1f}% | F0_std={row['f0_std_hz']:5.2f}Hz | "
                f"drift={row['anchor_delta_db']:+5.2f}dB | pace={row['anchor_speaking_ratio']:.2f}x | "
                f"dur={row['total_dur_s']:5.1f}s"
            )

    print("\n================ SIDE-BY-SIDE SHORT SCREEN ================")
    for case_id, _, _, _, _ in SHORT_CASES:
        print(f"\n--- {case_id} ---")
        for m in all_models:
            row = (
                baselines["short"].get(case_id, {}).get(m)
                if m in ("r4_10444", "main_9000")
                else results["short"].get(m, {}).get(case_id)
            )
            if not row:
                continue
            print(
                f"  {m:10s} | HNR={row['hnr']:.3f} | WER={row.get('wer', 0)*100:5.1f}% | dur={row['dur_s']:5.2f}s"
            )

    out_json = args.out_dir / "report.json"
    out_json.write_text(
        json.dumps({"results": results, "baselines": baselines}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved 2k/4k screen report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
