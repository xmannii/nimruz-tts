# Pashmak-1 (`nimruz-tts`) — Live Handoff

**Last updated:** 2026-12-18 23:58 (+03:30)

## Current Status
1. **Phase 0 (Local Verification on M4 Mac): 100% DONE & VERIFIED.**
   - All unit tests pass (`10/10`), AudioVAE 16 kHz → 48 kHz round-trip verified (`0.9971` log-STFT corr), MLX ↔ PyTorch parity verified (`cos ≥ 0.99975`), 210-layer Hybrid LoRA (`222.3M` params) merge verified (`cos = 1.000000`), voice KV-cache baking verified (`cos ≥ 0.999984`), and full end-to-end local smoke test (`extract → dataset → train → export → MLX`) passed (`HNR = 0.8306`).
2. **Phase 1 (Data Curation & Latent Extraction): ACTIVE ON KAGGLE (`Notebook 1`).**
   - `xmanii/nimruz-caramel2-latents` (private HF dataset) ALREADY contains:
     - `shard_replay_00000.pt` (200 expressive 6-tone English Caramel-2 clips, 0.25h, 3.0 MB) + `silence_patch.pt`
     - `shard_mana_00000.pt` .. `shard_mana_00027.pt` (**19.06h**, 14,336 clips, `avg HNR = 0.822`!) and actively climbing (~35h/hr).
   - Notebook 1 ([kaggle/01_extract_persian_latents.ipynb](kaggle/01_extract_persian_latents.ipynb)) is processing `mana` (45h cap) → `neyshekar` (45h cap) → `yodas2_sidon` → `nava_yt` → `cv22_sidon` + uploading `ref_clips/` at the end. ETA: ~2–2.5 hrs remaining.
3. **Quick Sanity Pilot (500 Steps): READY TO LAUNCH / STARTING ON KAGGLE (`Notebook 3`).**
   - [kaggle/03_quick_sanity_test.ipynb](kaggle/03_quick_sanity_test.ipynb) trains 500 steps on `2× T4` using the ~20h+ `mana` + `replay` snapshot currently on HF, pushing checkpoints at **step 250 (~35 min)** and **step 500 (~1 hr)** to **`xmanii/pashmak-sanity-pilot`**.
4. **Full Training (`Notebook 2`): READY ONCE NOTEBOOK 1 FINISHES.**
   - [kaggle/02_train_caramel2_fa.ipynb](kaggle/02_train_caramel2_fa.ipynb) runs `2× T4` DDP (`eff_bs=16`, FP16 + 8-bit AdamW + grad checkpointing) to **4,500 steps** (~10–15h = 1–2 free Kaggle sessions), auto-uploading every 500 steps to **`xmanii/nimruz-caramel2-fa-ckpts`** and auto-resuming on next run.

---

## Exact Commands for Next Chat

### 1. Check Live Progress on Hugging Face (Data Shards & Checkpoints)
```bash
# Check uploaded latent shards & exact hours
.venv/bin/python -c '
import json
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
info = api.dataset_info("xmanii/nimruz-caramel2-latents", files_metadata=True)
for m in sorted(s.rfilename for s in info.siblings if s.rfilename.startswith("manifest_")):
    p = hf_hub_download("xmanii/nimruz-caramel2-latents", m, repo_type="dataset", force_download=True)
    rows = [json.loads(l) for l in open(p) if l.strip()]
    print(f"{m:25s}: {len(rows):6d} clips | {sum(r[\"dur\"] for r in rows)/3600:6.2f}h")
'

# Check sanity pilot checkpoints
.venv/bin/python -c '
from huggingface_hub import HfApi
for repo in ("xmanii/pashmak-sanity-pilot", "xmanii/nimruz-caramel2-fa-ckpts"):
    print("===", repo, "===")
    for f in HfApi().list_repo_files(repo, repo_type="model"):
        print(" ", f)
'
```

### 2. Pull a Checkpoint, Merge, Bake a Persian Voice & Listen on M4 Mac
```bash
# A. Download checkpoint (example: step 500 from sanity pilot)
.venv/bin/hf download xmanii/pashmak-sanity-pilot checkpoints/ckpt_step_000500.safetensors --local-dir outputs/ckpts_pilot

# B. Merge LoRA into standalone drop-in Caramel-2 folder
.venv/bin/python -m train.export_mlx \
    --weights-dir weights/caramel-2 \
    --checkpoints outputs/ckpts_pilot/checkpoints/ckpt_step_000500.safetensors:1.0 \
    --out-dir outputs/pashmak_pilot_500

# C. Download a clean Persian reference clip from ref_clips/ (or grab 1 clean clip from Mana-TTS part 1)
.venv/bin/hf download --repo-type dataset xmanii/nimruz-caramel2-latents --include "ref_clips/*" --local-dir outputs/ref_clips

# D. Bake Persian voice into voices.safetensors (keep stock English aliases too if desired)
.venv/bin/python -m nimruz_tts.bake_voices \
    --weights-dir outputs/pashmak_pilot_500 \
    --audiovae weights/voxcpm2-vae/audiovae.pth \
    --keep-existing weights/caramel-2/voices.safetensors \
    --voice caramel-2-female=outputs/ref_clips/ref_clips/<CLEAN_CLIP>.wav \
    --out outputs/pashmak_pilot_500/voices.safetensors

# E. Run sealed 50-prompt Persian eval (start with --limit 10 --best-of 2 for fast listening!)
.venv/bin/python -m nimruz_tts.eval_bench \
    --weights-dir outputs/pashmak_pilot_500 \
    --voice caramel-2-female \
    --out-dir outputs/eval_pilot_500 \
    --best-of 2 --limit 10
```

### 3. Next Product Milestones After v1 (Step 4,500)
1. **3-way WARP Average** (`s3000:0.35 + s3750:0.25 + s4500:0.40`) via `train.export_mlx` + full 50-prompt Whisper-large-v3-turbo WER/CER audit.
2. **Multi-voice Persian library:** Bake 5–10 distinct Persian voices (`pashmak-narrator`, `pashmak-female`, `pashmak-male`, `pashmak-reel`, etc.) into `voices.safetensors`.
3. **v1.5 Polish (if needed):** Text-only `Homo-GE2PE` Harakat/Ezafe pass + 15–30 min studio colloquial Persian & FA–EN code-switching + expand `textnorm.py` (Iranian phone number chunking, `DD/MM/YYYY`, `$`, `€`, units).
4. **Closed-source API Server:** FastAPI + PyTorch CUDA Graphs (`/v1/audio/speech` + 320 ms WebSocket streaming) targeting an 8 GB NVIDIA RTX card.
