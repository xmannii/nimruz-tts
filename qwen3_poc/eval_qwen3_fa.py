"""Zero-G2P Raw-Persian audition & benchmark for Qwen3-TTS (baseline vs fine-tuned POC).

Feeds RAW Persian script (ZERO G2P!) directly to Qwen3-TTS using our exact 8 Pashmak
benchmark sentences covering colloquial homographs (`تو`, `یکم`), lexical vowels (`دنج`,
`می‌شنویم`), raw English code-switching (`Latency سرور`, `کل تیم Backend`, `Demoمون`,
`GPU`, `اروری`), Ezafe homographs, pacing/questions, and a 3-paragraph narration.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
from scipy import signal

from data.extract_latents import acoustic_metrics
from nimruz_tts.g2p_negara import normalize_mixed_text
from qwen3_poc.prosody_filter import measure_prosody_stability

RAW_PERSIAN_BENCH = [
    (
        "01_podcast_story",
        "راستش یه چیزی که خیلی دیر فهمیدم این بود که بهترین تصمیم‌های زندگی، معمولاً تو لحظه‌های ساده و بی‌سروصدا گرفته می‌شن؛ نه وقتی همه‌چیز کاملاً آماده‌ست.",
    ),
    (
        "02_podcast_cafe",
        "دیروز عصر ساعت ۱۷:۴۵ رفتم یه کافه دنج نزدیک پارک، یه لیوان چای داغ سفارش دادم و دو ساعت تمام بدون گوشی نشستم به کتاب خوندن.",
    ),
    (
        "03_news_formal",
        "گزارش جدید بانک مرکزی نشان می‌دهد نرخ تورم ماهانه در بهمن‌ماه به ۲.۴ درصد رسیده و حجم معاملات آنلاین بیش از ۳۵ درصد رشد کرده است.",
    ),
    (
        "04_tech_codeswitch",
        "وقتی Latency سرور رو زیر ۲۰۰ میلی‌ثانیه آوردیم، کل تیم Backend نفس راحت کشید و Demoمون روی GPU بدون هیچ اروری اجرا شد.",
    ),
    (
        "05_homographs_ezafe",
        "آن میز چوبی قدیمی بود، ولی روی میز چوبی آشپزخانه یک کاسه سوپ داغ و دو تکه نان تازه گذاشتم؛ کنار پنجره هم صدای باران پاییزی می‌آمد.",
    ),
    (
        "06_happy_expressive",
        "ایول! بالاخره مدل جدیدمون آماده شد! باورم نمی‌شه انقدر طبیعی و تمیز فارسی حرف می‌زنه!",
    ),
    (
        "07_pacing_pauses",
        "یه لحظه صبر کن! راستش می‌دونی سخت‌ترین بخش کار چیه؟ اینکه وسط این همه شلوغی، بتونی یه نفس عمیق بکشی، آروم فکر کنی، و بعد تصمیم درست رو بگیری.",
    ),
    (
        "08_colloquial_homographs",
        "اون موقع بود که متوجه شدم، وقتی سرعت ذهنمون رو یکم کم می‌کنیم، تازه صدای واقعی خودمون رو می‌شنویم و همه چیز خیلی شفاف‌تر می‌شه.",
    ),
]


def _pick_language(model, requested: str) -> str:
    """Use requested language if registered in config.talker_config.codec_language_id, else 'Auto'."""
    tcfg = getattr(getattr(model, "model", model), "config", None)
    lang_map = getattr(getattr(tcfg, "talker_config", None), "codec_language_id", None) or {}
    lower_keys = {str(k).lower(): str(k) for k in lang_map}
    if requested.lower() in lower_keys:
        return requested
    return "Auto"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audition Qwen3-TTS on raw Persian (zero G2P)")
    parser.add_argument("--model-path", type=str, required=True, help="HF model ID or local checkpoint dir")
    parser.add_argument("--refs-json", type=Path, required=True, help="eval_refs.json written by prepare_data.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--language", type=str, default="Persian", help="Target language name (falls back to Auto on stock base)")
    parser.add_argument("--icl-mode", action="store_true", help="Use ICL ref_text mode instead of training-matched x_vector_only + non_streaming_mode")
    parser.add_argument("--no-expand-numbers", action="store_true", help="Skip number/time/date expansion before raw Persian synthesis")
    parser.add_argument("--max-refs", type=int, default=2, help="Number of reference voices to audition (default 2: held-out + in-domain)")
    parser.add_argument("--push-to-hub", type=str, default="", help="Optional private HF repo to upload eval WAVs")
    parser.add_argument("--hub-subdir", type=str, default="eval_poc", help="Subdirectory inside HF repo")
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSModel

    args.out_dir.mkdir(parents=True, exist_ok=True)
    refs: List[dict] = json.loads(args.refs_json.read_text(encoding="utf-8"))[: max(1, args.max_refs)]
    if not refs:
        raise RuntimeError(f"No reference voices found in {args.refs_json}")

    print(f"[eval] Loading {args.model_path}...", flush=True)
    tts = Qwen3TTSModel.from_pretrained(
        args.model_path,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    lang = _pick_language(tts, args.language)
    x_vec_only = not bool(args.icl_mode)
    print(f"[eval] Active language={lang!r} | x_vector_only={x_vec_only} | non_streaming_mode={x_vec_only} | refs={[r['name'] for r in refs]}", flush=True)

    summary = []
    for ref in refs:
        prompt = tts.create_voice_clone_prompt(
            ref_audio=ref["ref_audio"],
            ref_text=ref["ref_text"],
            x_vector_only_mode=x_vec_only,
        )
        ref_dir = args.out_dir / ref["name"]
        ref_dir.mkdir(parents=True, exist_ok=True)
        for cid, raw_text in RAW_PERSIAN_BENCH:
            synth_text = raw_text if args.no_expand_numbers else normalize_mixed_text(raw_text)
            t0 = time.perf_counter()
            wavs, sr = tts.generate_voice_clone(
                text=synth_text,
                language=lang,
                voice_clone_prompt=prompt,
                non_streaming_mode=x_vec_only,
                max_new_tokens=300,
            )
            gen_s = time.perf_counter() - t0
            wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            dur = len(wav) / float(sr)
            rtf = gen_s / max(dur, 1e-3)
            out_wav = (ref_dir / f"{cid}.wav").resolve()
            sf.write(str(out_wav), wav, int(sr), subtype="PCM_16")

            wav16 = signal.resample_poly(wav, 2, 3).astype(np.float32) if int(sr) == 24000 else wav
            hnr = round(float(acoustic_metrics(wav16, 16000)["hnr"]), 3)
            pstats = measure_prosody_stability(wav, sr=int(sr))
            row = {
                "ref": ref["name"],
                "ref_split": ref.get("split", "unknown"),
                "id": cid,
                "language": lang,
                "dur_s": round(dur, 2),
                "gen_s": round(gen_s, 2),
                "rtf": round(rtf, 3),
                "hnr": hnr,
                "rms_range_db": pstats["rms_range_db"],
                "f0_ratio": pstats["f0_ratio"],
                "text": raw_text,
                "wav": str(out_wav),
            }
            summary.append(row)
            print(
                f"  [{ref['name']}/{cid}] dur={dur:.2f}s rtf={rtf:.2f} HNR={hnr:.3f} "
                f"rms_rng={pstats['rms_range_db']:.1f}dB f0_rat={pstats['f0_ratio']:.2f}",
                flush=True,
            )

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval] Saved {len(summary)} WAVs -> {args.out_dir}", flush=True)

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.out_dir),
            repo_id=args.push_to_hub,
            repo_type="model",
            path_in_repo=args.hub_subdir,
            commit_message=f"Upload Qwen3-TTS Persian POC eval ({args.hub_subdir})",
        )
        print(f"[hub] Uploaded eval WAVs to private {args.push_to_hub}/{args.hub_subdir}", flush=True)


if __name__ == "__main__":
    main()
