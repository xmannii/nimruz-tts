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
!pip -q install huggingface_hub safetensors tokenizers==0.22.2 soundfile scipy pyarrow bitsandbytes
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

## Full training on two T4s

Import [Notebook 2](02_train_caramel2_fa.ipynb) into Kaggle. Set Internet on, enable the HF_TOKEN secret and select **GPU T4 x2**. Use **Save & Run All**. The notebook clones GitHub and downloads the pinned private dataset revision, including all 800 replay clips. No separate extraction or local patch is needed.

A fresh run should log 58,120 clips, 72,000 scheduled examples and 51,556 clips eligible for same-speaker pairing. The other 6,564 clips remain in the training set. They include 6,556 Nava clips with recording identifiers and eight Neyshekar clips without a second recording from that speaker.

| Source | Clips | Scheduled examples | Share |
|---|---:|---:|---:|
| Mana | 18,432 | 28,800 | 40% |
| Neyshekar | 32,332 | 32,400 | 45% |
| Nava YouTube | 6,556 | 7,200 | 10% |
| English replay | 800 | 3,600 | 5% |

These are primary clip counts over 4,500 steps at effective batch size 16. Extra reference and pause audio changes the duration mix. Keep the dataset revision, seed, effective batch size and total step count fixed across sessions. The notebook picks the latest complete weights and JSON pair, then skips consumed schedule rows. Optimizer, scaler and augmentation RNG state restart.

[Notebook 3](03_quick_sanity_test.ipynb) is a separate pilot. It uses the current Hub snapshot and saves to a different checkpoint repo.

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
