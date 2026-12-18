# Running Nimruz Caramel-2 FA on Kaggle (`2× T4` Free Tier)

This guide runs **Phase 1 (Data + Latents)** and **Phase 2/3 (2× T4 DDP Training)** for **\$0** on Kaggle (30 hrs/week free, 12-hour unattended "Save & Run All" sessions), with automatic checkpoint backup/resume on Hugging Face Hub.

## Prerequisites
1. Push this `nimruz-tts` repo to GitHub (or upload as a Kaggle Dataset).
2. Add your Hugging Face write token as a Kaggle Secret named `HF_TOKEN`.
3. Enable **Internet ON** and select Accelerator **`GPU T4 x2`** in your Kaggle Notebook.

---

## Notebook 1: Phase 1 — Stream-Extract Clean Persian Latent Shards (~1.2 GB total)

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

# 1. Install deps + clone repo
!pip -q install huggingface_hub safetensors tokenizers soundfile scipy pyarrow bitsandbytes
!git clone https://github.com/xmannii/nimruz-tts.git /kaggle/working/nimruz-tts
%cd /kaggle/working/nimruz-tts

# 2. Download ONLY VoxCPM2 AudioVAE encoder (377 MB)
!hf download openbmb/VoxCPM2 audiovae.pth --local-dir /tmp/voxcpm2-vae

# 3. Stream clean commercial Persian corpora -> compact float16 latent shards (~11.5 MB/hr)
#    and push shards straight to your private HF dataset repo!
!python -m data.extract_latents \
    --audiovae /tmp/voxcpm2-vae/audiovae.pth \
    --out-dir /tmp/latents_fa \
    --sources mana neyshekar cv22_sidon yodas2_sidon \
    --max-hours-per-source 45 \
    --device cuda \
    --push-to-hub xmanii/nimruz-caramel2-latents
```

*(Optional: also run `data/generate_replay.py` locally on your M4 Mac for ~300–500 expressive 6-tone English Caramel-2 clips, extract them with `data.extract_latents --sources local`, and upload `shard_replay_*.pt` to `xmanii/nimruz-caramel2-latents` so ~10% of batches keep Caramel-2's 6 tones & code-switching sharp!)*

---

## Notebook 2: Phase 2 (1,000-Step Pilot) & Phase 3 (Full 4,500-Step Run) on `2× T4`

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

!pip -q install huggingface_hub safetensors tokenizers soundfile scipy bitsandbytes
!git clone https://github.com/xmannii/nimruz-tts.git /kaggle/working/nimruz-tts
%cd /kaggle/working/nimruz-tts

# 1. Download base Caramel-2 weights (2.39 GB) + compact latent shards (~1.2 GB) into /tmp
!hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors caramel.py LICENSE NOTICE --local-dir /tmp/caramel-2
!hf download --repo-type dataset xmanii/nimruz-caramel2-latents --local-dir /tmp/latents_fa

# 2. Launch 2x T4 DDP training (batch 1 x 2 GPUs x grad_accum 8 = eff_bs 16)
#    Uses FP16 + FP32 trainable master weights + GradScaler + 8-bit AdamW + grad checkpointing (~7.5 GB VRAM/GPU)
#    Auto-pushes ~445 MB checkpoints to HF Hub every 500 steps and exits cleanly at 11.0h.
!torchrun --nproc_per_node=2 -m train.train_caramel \
    --weights-dir /tmp/caramel-2 \
    --data-dir /tmp/latents_fa \
    --out-dir /kaggle/working/runs/pilot_v1 \
    --precision fp16 \
    --grad-checkpoint \
    --use-8bit-adam \
    --batch-size 1 \
    --grad-accum 8 \
    --max-steps 1000 \
    --save-every 500 \
    --max-hours 11.0 \
    --push-to-hub xmanii/nimruz-caramel2-fa-ckpts
```

### Resuming Next Session (Steps 1000 → 4500)
Download the latest checkpoint from `xmanii/nimruz-caramel2-fa-ckpts` and pass `--resume /tmp/ckpt_step_001000.safetensors --max-steps 4500`!

### Exporting & Listening Locally on Your M4 Mac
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
