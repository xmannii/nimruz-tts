#!/usr/bin/env bash
# Pashmak-2 — One-command RTX 4090 (24 GB BF16) training launcher:
#   1) Downloads pinned 116-shard latent dataset (85.36h) + base Caramel-2 + Negara v7.1 (32 MB)
#   2) Generates (or reuses) `phonemes_negara_v71_r4.jsonl` sidecar & uploads to HF
#   3) Runs BF16 Full-`base_lm` + LoRA(`residual_lm` + `LocDiT`) training with auto-resume & HF Hub backup
#
# Required env vars:
#   export HF_TOKEN="hf_..."
# Optional overrides:
#   MAX_STEPS=9000 CKPT_REPO="xmanii/pashmak-v2-negara-ckpts" ./scripts/train_rtx4090_v2.sh

set -euo pipefail

: "${HF_TOKEN:?Set HF_TOKEN (Hugging Face write token) before running}"

DATA_REPO="${DATA_REPO:-xmanii/nimruz-caramel2-latents}"
DATA_REV="${DATA_REV:-34a2f4d97c58f0456df86d0d441f073d45818845}"
CKPT_REPO="${CKPT_REPO:-xmanii/pashmak-v2-negara-ckpts}"
WORKDIR="${WORKDIR:-/workspace/pashmak_v2}"
MAX_STEPS="${MAX_STEPS:-4500}"
SAVE_EVERY="${SAVE_EVERY:-500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"   # eff_bs = 16
LR="${LR:-6e-5}"                # conservative peak LR for full 14L base_lm FT
MIN_LR="${MIN_LR:-6e-6}"
EMBED_LR_MULT="${EMBED_LR_MULT:-2.0}"
WARMUP_STEPS="${WARMUP_STEPS:-200}"
MAX_HOURS="${MAX_HOURS:-9.5}"

mkdir -p "$WORKDIR"/{data,weights,ckpts}

echo "=== 1. Installing Python deps (BF16 + 8-bit AdamW + Negara v7.1) ==="
pip -q install -U huggingface_hub safetensors "tokenizers==0.22.2" "transformers==4.57.6" soundfile scipy bitsandbytes

echo "=== 2. Downloading base Caramel-2, Negara v7.1 (32 MB), and pinned 85.4h latent shards ==="
hf download naklecha/caramel-2 --local-dir "$WORKDIR/weights/caramel-2"
hf download Reza2kn/negara-g2p-clean-v7.1 --local-dir "$WORKDIR/weights/negara-g2p-v7.1"
hf download "$DATA_REPO" --repo-type dataset --revision "$DATA_REV" --local-dir "$WORKDIR/data"

echo "=== 3. Ensuring Negara v7.1 phoneme sidecar exists (zero audio re-extraction) ==="
python -m data.phonemize_manifests \
    --data-dir "$WORKDIR/data" \
    --negara-dir "$WORKDIR/weights/negara-g2p-v7.1" \
    --device cuda \
    --batch-size 128 \
    --num-beams 1 \
    --push-to-hub "$DATA_REPO"

echo "=== 4. Checking private checkpoint repo for auto-resume ==="
RESUME_ARG=""
LATEST_CKPT=$(python - <<PY
from huggingface_hub import HfApi, hf_hub_download
from pathlib import Path
import os
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo("$CKPT_REPO", repo_type="model", private=True, exist_ok=True)
files = set(api.list_repo_files("$CKPT_REPO", repo_type="model"))
pairs = sorted(
    f for f in files
    if f.startswith("checkpoints/ckpt_step_") and f.endswith(".safetensors")
    and f.replace(".safetensors", ".json") in files
)
if pairs:
    latest = pairs[-1]
    p = hf_hub_download("$CKPT_REPO", latest, local_dir="$WORKDIR/ckpts")
    hf_hub_download("$CKPT_REPO", latest.replace(".safetensors", ".json"), local_dir="$WORKDIR/ckpts")
    print(p)
PY
)
if [ -n "$LATEST_CKPT" ]; then
  echo "Resuming from $LATEST_CKPT"
  RESUME_ARG="--resume $LATEST_CKPT"
fi

echo "=== 5. Launching Pashmak-2 (Negara v7.1 Phonemic + Full 14L base_lm BF16) ==="
python -m train.train_caramel \
  --weights-dir "$WORKDIR/weights/caramel-2" \
  --data-dir "$WORKDIR/data" \
  --out-dir "$WORKDIR/ckpts" \
  --precision bf16 \
  --full-base-lm \
  --embed-lr-mult "$EMBED_LR_MULT" \
  --lora-r 64 \
  --lora-alpha 64 \
  --text-mode phoneme \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --max-steps "$MAX_STEPS" \
  --warmup-steps "$WARMUP_STEPS" \
  --lr "$LR" \
  --min-lr "$MIN_LR" \
  --grad-checkpoint \
  --use-8bit-adam \
  --save-every "$SAVE_EVERY" \
  --max-hours "$MAX_HOURS" \
  --require-full-mix \
  --push-to-hub "$CKPT_REPO" \
  $RESUME_ARG
