# Running Nimruz Caramel-2 FA on Kaggle (`2× T4` Free Tier)

This guide runs **Phase 1 (Data + Latents)** and **Phase 2/3 (2× T4 DDP Training)** for **\$0** on Kaggle (30 hrs/week free, 12-hour unattended "Save & Run All" sessions), with automatic checkpoint backup/resume on Hugging Face Hub.

## Notebook 1 — expand the existing dataset

Import [01_extract_persian_latents.ipynb](01_extract_persian_latents.ipynb) into a private Kaggle notebook. Enable Internet, one GPU and the write-enabled `HF_TOKEN` secret. Run all once. The extraction code is included. Rebuild the notebook with `python3 scripts/build_extraction_notebook.py` after changing the extractor, normalizer or encoder.

Neyshekar resumes first. YODAS2 uses timed Persian utterances. Common Voice requires [access](https://huggingface.co/datasets/sarulab-speech/commonvoice22_sidon). Only training splits are used. Each source can reach 250 hours total if enough audio passes filtering. Only run one writer. Each private Hub commit includes the shard, manifest and progress. Re-running can scan the last input file again and skip saved IDs.

Keep the final revision from the summary. Review new samples for alignment and duplicates before changing training quotas and the training revision. The existing training recipe still selects the original four sources.

## Notebook 2 — Pashmak-2 R4 on two T4s

Import [Notebook 2](02_train_caramel2_fa.ipynb) into a private Kaggle notebook. Select T4 ×2, turn on Internet, enable the write-enabled HF_TOKEN secret and run all. The notebook embeds the project sources. Rebuild with `python3 scripts/build_training_notebook.py` after edits.

Use **Save Version → Save & Run All**. Launch only one training job. The first launch pins the latest private dataset commit and both model revisions in `xmanii/pashmak-2-r4-overnight/snapshot.json`. It validates Mana, Neyshekar, Nava and 800 English replay clips. Sidon data stays outside this run. Two R4 workers generate labels, excluding up to 1% suspect labels per worker. Later runs reuse the private cache.

The 11 h 15 min budget includes setup and phonemization. The 20,000-update ceiling is a safety limit. Each pass shuffles eligible Persian targets without replacement and inserts English replay in one random slot per 20 examples. Hold out 32 distinct transcripts per Persian source, removing matches from training targets and speaker references. Effective batch size is 16.

The first 20 updates are checked in place. Watch for `[health] PASS`, then the first private upload at step 100. Subsequent saves occur every 500 updates and at timeout. The trainer evaluates the same 96 clips with fixed diffusion noise and logs the lowest validation loss in each checkpoint JSON. Compare that step with the latest by listening. The metric is a proxy. Reruns restore weights and schedule position. Optimizer, scaler and augmentation RNG state restart.

[Notebook 3](03_quick_sanity_test.ipynb) is a separate pilot. It uses the current Hub snapshot and saves to a different checkpoint repo.

For Pashmak-2, download the matching JSON and safetensors from the new private model repo and use `scripts/audition_pashmak.py --text-mode phoneme` with the matching R4 sources.

### Legacy Pashmak-1 export on the M4
```bash
# 1. Download 1 checkpoint (pilot) or 3 checkpoints (WARP average)
.venv/bin/hf download xmanii/nimruz-caramel2-fa-ckpts checkpoints/ckpt_step_001000.safetensors --local-dir outputs/ckpts

# 2. Merge LoRA -> standalone drop-in Caramel-2 model
.venv/bin/python -m train.export_mlx \
    --weights-dir weights/caramel-2 \
    --checkpoints outputs/ckpts/checkpoints/ckpt_step_001000.safetensors:1.0 \
    --out-dir outputs/nimruz_pilot_1000

# 3. Bake Persian voice(s) into voices.safetensors & run sealed 50-prompt benchmark!
.venv/bin/python -m nimruz_tts.bake_voices \
    --weights-dir outputs/nimruz_pilot_1000 \
    --audiovae weights/voxcpm2-vae/audiovae.pth \
    --voice nimruz-female=path/to/clean_persian_ref.wav \
    --out outputs/nimruz_pilot_1000/voices.safetensors

.venv/bin/python -m nimruz_tts.eval_bench \
    --weights-dir outputs/nimruz_pilot_1000 \
    --voice nimruz-female \
    --out-dir outputs/eval_pilot_1000
```
