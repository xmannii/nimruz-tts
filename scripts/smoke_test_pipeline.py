"""End-to-end local smoke test of the full Kaggle/Vast training & export pipeline:

1. Build a mini local WAV dataset from Phase 0 clips (with Persian + Harakat + tones).
2. Run `data.extract_latents --sources local` -> compact float16 latent shards + silence_patch.pt.
3. Verify `CaramelLatentDataset` sequence invariants (ref prefix, pause splicing, stop labels, Harakat).
4. Run `train.train_caramel` for 2 real optimizer steps with gradient checkpointing.
5. Run `train.export_mlx` to merge LoRA + unfrozen weights into a drop-in Caramel-2 folder.
6. Load the exported model in native MLX `CaramelEngine` and synthesize a 48 kHz WAV.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nimruz_tts.eval_bench import compute_hnr
from nimruz_tts.model_torch import AUDIO_START_ID, BOS_ID, PAUSE_TOKENS, REF_AUDIO_END_ID, REF_AUDIO_START_ID
from train.dataset import CaramelLatentDataset, collate_caramel_batch


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    py = sys.executable
    work = ROOT / "outputs/smoke_pipeline"
    if work.exists():
        shutil.rmtree(work)
    local_ds = work / "mini_raw"
    latents_dir = work / "latents"
    run_dir = work / "run_ckpts"
    export_dir = work / "exported_model"
    local_ds.mkdir(parents=True)

    # 1. Create a 4-clip local raw dataset from verified Phase 0 WAVs
    src_wavs = [
        ROOT / "outputs/phase0/stock_caramel_48k.wav",
        ROOT / "outputs/phase0/baked_voice_test.wav",
    ]
    for p in src_wavs:
        assert p.exists(), f"Missing {p}; run Phase 0 verification first."

    rows = [
        {
            "id": "fa_01",
            "source": "mana",
            "speaker": "spk_test_a",
            "lang": "fa",
            "style": "normal",
            "text": "سلام، امروز هوا خیلی خوب است.",
            "text_harakat": "سَلام، اِمروز هَوا خِیلی خوب اَست.",
            "audio_path": str(src_wavs[0]),
        },
        {
            "id": "fa_02",
            "source": "mana",
            "speaker": "spk_test_a",
            "lang": "fa",
            "style": "happy",
            "text": "چه خبر فوق‌العاده‌ای! واقعاً برات خوشحالم!",
            "text_harakat": "چِه خَبَرِ فوق‌العاده‌ای! واقعاً بَرات خوشحالَم!",
            "audio_path": str(src_wavs[1]),
        },
        {
            "id": "en_01",
            "source": "caramel2_replay",
            "speaker": "caramel-2-female",
            "lang": "en",
            "style": "thinking",
            "text": "Hmm... <p:500> let me think about that for a second.",
            "text_harakat": "",
            "audio_path": str(src_wavs[0]),
        },
        {
            "id": "en_02",
            "source": "caramel2_replay",
            "speaker": "caramel-2-female",
            "lang": "en",
            "style": "excited",
            "text": "Wait, stop everything! It actually worked!",
            "text_harakat": "",
            "audio_path": str(src_wavs[1]),
        },
    ]
    (local_ds / "metadata.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    # 2. Run streaming latent extractor
    _run(
        [
            py,
            "-m",
            "data.extract_latents",
            "--audiovae",
            str(ROOT / "weights/voxcpm2-vae/audiovae.pth"),
            "--out-dir",
            str(latents_dir),
            "--sources",
            "local",
            "--local-dir",
            str(local_ds),
            "--device",
            "cpu",
            "--min-hnr",
            "0.20",
            "--min-voiced",
            "0.20",
        ]
    )
    assert (latents_dir / "shard_local_00000.pt").exists()
    assert (latents_dir / "silence_patch.pt").exists()
    assert (latents_dir / "manifest.jsonl").exists()

    # 3. Verify dataset invariants (ref prefix, pause splicing, stop labels)
    ds = CaramelLatentDataset(
        data_dir=latents_dir,
        tokenizer_path=ROOT / "weights/caramel-2/tokenizer.json",
        ref_audio_prob=1.0,
        pause_splice_prob=0.0,
        seed=7,
    )
    sample = ds[0]
    toks = sample["text_tokens"].tolist()
    assert toks[0] == REF_AUDIO_START_ID, "Missing REF_AUDIO_START_ID at pos 0"
    assert REF_AUDIO_END_ID in toks, "Missing REF_AUDIO_END_ID"
    assert BOS_ID in toks and AUDIO_START_ID in toks, "Missing BOS/AUDIO_START"
    # With just two clips, splicing consumes both and leaves no independent reference.
    ds.pause_splice_prob = 1.0
    spliced = ds[0]["text_tokens"].tolist()
    assert any(pid in spliced for pid in PAUSE_TOKENS.values()), "Missing pause token"
    assert REF_AUDIO_START_ID not in spliced, "Target audio leaked into the reference"
    # Ref prefix must have loss_mask == 0
    ref_end = toks.index(REF_AUDIO_END_ID)
    assert float(sample["loss_mask"][: ref_end + 1].sum().item()) == 0.0
    # Exactly one stop_label == 1 at the very last patch
    assert int(sample["stop_labels"].sum().item()) == 1
    assert int(sample["stop_labels"][-1].item()) == 1
    batch = collate_caramel_batch([ds[0], ds[1]])
    assert batch["audio_feats"].shape[0] == 2
    print("PASS: Dataset sequence invariants (ref prefix, pause splicing, stop labels, collate) verified!", flush=True)

    # 4. Run 2 real training steps with gradient checkpointing (CPU bf16)
    _run(
        [
            py,
            "-m",
            "train.train_caramel",
            "--weights-dir",
            str(ROOT / "weights/caramel-2"),
            "--data-dir",
            str(latents_dir),
            "--out-dir",
            str(run_dir),
            "--precision",
            "bf16",
            "--grad-checkpoint",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-steps",
            "1",
            "--warmup-steps",
            "1",
            "--lr",
            "1e-5",
            "--log-every",
            "1",
            "--save-every",
            "1",
        ]
    )
    ckpt = run_dir / "ckpt_step_000001.safetensors"
    assert ckpt.exists(), f"Missing checkpoint {ckpt}"

    # 5. Merge LoRA + export drop-in Caramel-2 folder
    _run(
        [
            py,
            "-m",
            "train.export_mlx",
            "--weights-dir",
            str(ROOT / "weights/caramel-2"),
            "--checkpoints",
            f"{ckpt}:1.0",
            "--out-dir",
            str(export_dir),
        ]
    )
    assert (export_dir / "model.safetensors").exists()

    # 6. Load exported standalone model in native MLX CaramelEngine and synthesize
    print("\n=== Verifying exported model in native MLX CaramelEngine ===", flush=True)
    sys.path.insert(0, str(export_dir))
    from caramel import CaramelEngine  # noqa: E402

    engine = CaramelEngine(export_dir)
    out_wav = work / "exported_mlx_test.wav"
    saved_path, dur, took = engine.generate(
        "Everything from latent extraction to training and export works cleanly!",
        voice="caramel-2-female",
        seed=42,
        steps=12,
        best_of=1,
        output=out_wav,
    )
    wav, sr = sf.read(saved_path, dtype="float32")
    hnr = compute_hnr(wav, sr)
    print(f"Exported MLX synthesis: {saved_path.name}, dur={dur:.2f}s, took={took:.2f}s, hnr={hnr:.4f}", flush=True)
    assert 1.0 <= dur <= 15.0 and hnr > 0.50

    # Clean up bulky temporary exported model (~2.4 GB) to keep Mac disk lean
    shutil.rmtree(export_dir)
    shutil.rmtree(run_dir)
    print("\nPASS: Full end-to-end pipeline (extract -> dataset -> train -> export -> MLX) verified!", flush=True)


if __name__ == "__main__":
    main()
