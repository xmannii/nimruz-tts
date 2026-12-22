"""Head-to-head A/B: Auto Negara G2P-v3 vs Hand-Corrected Native Persian G2P on identical model, voice bank & seeds.

Separates frontend G2P/Ezafe mistakes from acoustic model quality on the exact `p1` passage and hard short prompts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nimruz_tts.api.audio import stitch_audio_chunks
from nimruz_tts.api.backends.mlx_backend import MLXTTSBackend
from nimruz_tts.eval_bench import compute_hnr

SR = 48000

P1_AUTO: List[str] = [
    "emruz havAye tehrAn sAf va xonak ast va behtarin zamAn barAye qadam zadan dar pArk va guS dAdan be yek ketAbe soti ast.",
    "dar sAlhAye axir, fanAvari tabdile matn be goftAre piSrafte SegeftAngizi karde ast.",
    "modelhAye qadimi mamulan lahni xoSk va tekrAri dAStand va pas az Cand jomle, Senavande xeyli zud xaste miSod.",
    "amA emruz paZuheSgarAn ruye hefze peyvastegiye sedA, tanaffose tabii va taqire dorost Ahang jomle tamarkoz kardeand.",
    "hadafe asli in ast ke revAyate tulAni daqiqan mAnande yek guyandeye vAqei dar estodiyo be guS berasad.",
    "yeki az CAleSAye mohem dar zabAne fArsi, talaffoze daqiqe kasreye ezAfe, adAde Candraqami va vAZehAye elmi ast.",
    "vaqti keyfiyyate zabte marja bAlA bASad va modele hAlohavAye jomleye qabli rA be xAter bespArad, pareSe nAgahAni lahn az beyn miravad.",
    "emruz havAye tehrAn sAf va xonak ast va behtarin zamAn barAye qadam zadan dar pArk va guS dAdan be yek ketAbe soti ast.",
]

# Exact same Negara trained phoneme alphabet (ACQSZabcdefghijklmnopqrstuvxyz) with Ezafe + vowel + consonant fixes:
#  [1] fanAvari->fanAvariye, goftAre->goftAr,, SegeftAngizi->Segeftangizi
#  [3] dorost Ahang->doroste Ahange
#  [4] berasad->beresad
#  [5] CAleSAye->CAleShAye
#  [6] modele->model, nAgahAni->nAgahAniye
P1_HAND_FIXED: List[str] = [
    "emruz havAye tehrAn sAf va xonak ast va behtarin zamAn barAye qadam zadan dar pArk va guS dAdan be yek ketAbe soti ast.",
    "dar sAlhAye axir, fanAvariye tabdile matn be goftAr, piSrafte Segeftangizi karde ast.",
    "modelhAye qadimi mamulan lahni xoSk va tekrAri dAStand va pas az Cand jomle, Senavande xeyli zud xaste miSod.",
    "amA emruz paZuheSgarAn ruye hefze peyvastegiye sedA, tanaffose tabii va taqire doroste Ahange jomle tamarkoz kardeand.",
    "hadafe asli in ast ke revAyate tulAni daqiqan mAnande yek guyandeye vAqei dar estodiyo be guS beresad.",
    "yeki az CAleShAye mohem dar zabAne fArsi, talaffoze daqiqe kasreye ezAfe, adAde Candraqami va vAZehAye elmi ast.",
    "vaqti keyfiyyate zabte marja bAlA bASad va model hAlohavAye jomleye qabli rA be xAter bespArad, pareSe nAgahAniye lahn az beyn miravad.",
    "emruz havAye tehrAn sAf va xonak ast va behtarin zamAn barAye qadam zadan dar pArk va guS dAdan be yek ketAbe soti ast.",
]

SHORT_AB: List[Tuple[str, str, str, str]] = [
    (
        "02_en_rtx",
        "normal",
        "model ro ruye Ar ti iks se hezAr o navad bA pAytorC fAyntiyun kardam, vali kudA Aut Af memori dAd.",
        "model ro ruye Ar ti eks si navad bA pAytorC fAyntiyun kardam, vali kudA Aut Av memori dAd.",
    ),
    (
        "04_en_suffix",
        "normal",
        "be nazaram yuzer ekspiriyens xeyli mohemtar az tedAde fiCer hAye mahsule, va bajet mun ro nesf kardim.",
        "be nazaram yuzer ekspiriyens xeyli mohemtar az tedAde fiCerhAye mahsule, va bajetemun ro nesf kardim.",
    ),
    (
        "07_fa_money_date",
        "normal",
        "mablaqe qAbele pardAxte SomA do milyun o haStsad o navad o panj hezAr o CahArsad o panjAh tumAn ast va dar tArixe bist o noh Azar hezAr o CahArsad o panj sAat nuzdah o nim jalase bargozAr xAhad Sod.",
        "mablaqe qAbele pardAxte SomA do milyun o haStsad o navad o panj hezAr o CahArsad o panjAh tumAn ast, va dar tArixe bist o nohe Azare hezAr o CahArsad o panj, sAate nuzdah o nim jalase bargozAr xAhad Sod.",
    ),
]


def count_patches(patches: np.ndarray | None, patch_size: int = 4) -> int:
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


def synth_long(
    backend: MLXTTSBackend,
    chunks: List[str],
    voice: str,
    mode: str,
    seed: int,
    steps: int = 10,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    audios: List[np.ndarray] = []
    stats: List[Dict[str, float]] = []
    prev_text = None
    prev_patches = None
    for ci, ph in enumerate(chunks):
        tseed = seed if (ci == len(chunks) - 1 and ph == chunks[0]) else (seed + ci)
        res, patches = backend.synthesize_with_patches(
            text=ph,
            voice=voice,
            style="normal",
            steps=steps,
            best_of=1,
            seed=tseed,
            prev_text=prev_text if mode == "bounded_cont" else None,
            prev_patches=prev_patches if mode == "bounded_cont" else None,
        )
        audios.append(res.audio)
        npatch = count_patches(patches)
        stats.append({
            "chunk": ci,
            "dur_s": round(len(res.audio) / SR, 2),
            "hnr": round(float(compute_hnr(res.audio, SR)), 3),
            "n_patches": npatch,
        })
        if mode == "bounded_cont" and 0 < npatch <= 64:
            prev_text = ph
            prev_patches = patches
        else:
            prev_text = None
            prev_patches = None
    stitched = stitch_audio_chunks(audios, [240] * (len(audios) - 1), rate=SR)
    return stitched, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "outputs/tmp_eval_p3_main/main_9000")
    ap.add_argument("--voices-path", type=Path, default=REPO_ROOT / "outputs/eval_p3_release/banks/voices_main_9000.safetensors")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/eval_hand_g2p_ab")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--long-steps", type=int, default=10)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    backend = MLXTTSBackend(weights_dir=args.weights_dir, voices_path=args.voices_path)

    summary: Dict[str, object] = {"long": {}, "short": {}}

    # 1. Best long takes: r_ali (bounded_cont, s42), r_aram (stateless, s42), r_saba (stateless, s43)
    long_specs = [
        ("r_ali", "bounded_cont", 42),
        ("r_aram", "stateless", 42),
        ("r_saba", "stateless", 43),
    ]
    for voice, mode, seed in long_specs:
        wav_fixed, st_fixed = synth_long(backend, P1_HAND_FIXED, voice, mode, seed, steps=args.long_steps)
        out_fixed = (args.out_dir / f"p1_{voice}_{mode}_s{seed}__hand_fixed.wav").resolve()
        sf.write(out_fixed, wav_fixed, SR, subtype="PCM_24")
        # Also write an A/B reel of ONLY the 5 changed sentences [1, 3, 4, 5, 6] (Auto -> Hand-Fixed)
        gap_inner = np.zeros(int(0.45 * SR), dtype=np.float32)
        gap_outer = np.zeros(int(0.95 * SR), dtype=np.float32)
        reel_parts: List[np.ndarray] = []
        for ci in (1, 3, 4, 5, 6):
            r_auto = backend.synthesize(text=P1_AUTO[ci], voice=voice, style="normal", steps=args.steps, best_of=1, seed=seed + ci)
            r_fix = backend.synthesize(text=P1_HAND_FIXED[ci], voice=voice, style="normal", steps=args.steps, best_of=1, seed=seed + ci)
            reel_parts.extend([r_auto.audio, gap_inner, r_fix.audio, gap_outer])
        out_reel = (args.out_dir / f"p1_changed_sentences_AB_{voice}_s{seed}.wav").resolve()
        sf.write(out_reel, np.concatenate(reel_parts), SR, subtype="PCM_24")
        summary["long"][f"{voice}_{mode}_s{seed}"] = {
            "hand_fixed_wav": str(out_fixed),
            "changed_5_ab_reel": str(out_reel),
            "dur_s": round(len(wav_fixed) / SR, 2),
            "mean_hnr": round(float(np.mean([c["hnr"] for c in st_fixed])), 3),
            "chunks": st_fixed,
        }
        print(f"[long] {voice} ({mode}, s{seed}) hand-fixed -> {out_fixed.name} | dur={len(wav_fixed)/SR:.1f}s | hnr={summary['long'][f'{voice}_{mode}_s{seed}']['mean_hnr']:.3f}", flush=True)

    # 2. Short A/B reel (Auto -> Hand-Fixed) on r_aram + r_ali for 02, 04, 07
    gap_inner = np.zeros(int(0.45 * SR), dtype=np.float32)
    gap_outer = np.zeros(int(0.95 * SR), dtype=np.float32)
    for voice in ("r_aram", "r_ali"):
        parts: List[np.ndarray] = []
        for pid, tone, ph_auto, ph_fix in SHORT_AB:
            ra = backend.synthesize(text=ph_auto, voice=voice, style=tone, steps=args.steps, best_of=1, seed=42)
            rf = backend.synthesize(text=ph_fix, voice=voice, style=tone, steps=args.steps, best_of=1, seed=42)
            p_fix = (args.out_dir / f"short_{voice}__{pid}__hand_fixed.wav").resolve()
            sf.write(p_fix, rf.audio, SR, subtype="PCM_24")
            parts.extend([ra.audio, gap_inner, rf.audio, gap_outer])
            summary["short"][f"{voice}__{pid}"] = {
                "auto_hnr": round(float(compute_hnr(ra.audio, SR)), 3),
                "fixed_hnr": round(float(compute_hnr(rf.audio, SR)), 3),
                "fixed_wav": str(p_fix),
            }
        out_sreel = (args.out_dir / f"short_AB_{voice}_auto_vs_hand_fixed.wav").resolve()
        sf.write(out_sreel, np.concatenate(parts), SR, subtype="PCM_24")
        print(f"[short] {voice} A/B reel -> {out_sreel.name}", flush=True)

    backend._executor.shutdown(wait=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done -> {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
