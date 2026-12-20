#!/usr/bin/env bash
# Pashmak-2.5 Two-Stage Launcher (Warm-Start from Pashmak-2 step 10,444 -> Studio Polish Cooldown)
#
# Designed for a single 24 GB RTX 4090 / A100 (BF16 native, ~$0.50/hr) or multi-session GPU pod.
#
# Stage 2A: Warm-start from Pashmak-2 step 10,444 + add PatchEncoder (feat_encoder) LoRA for tighter
#           unseen-voice cloning & first-word stability across the expanded 107h->350h clean corpus.
# Stage 2B: Studio Polish Cooldown on ONLY high-HNR studio-clean clips (--min-hnr 0.65, lr 1e-5 -> 1e-6).
#
# Usage:
#   export HF_TOKEN="hf_..."
#   STAGE2A_STEPS=10000 STAGE2B_STEPS=2500 ./scripts/train_pashmak25.sh

set -euo pipefail

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: export HF_TOKEN=hf_... (write token for private xmanii repos) before running." >&2
  exit 1
fi

DATASET_REPO="${DATASET_REPO:-xmanii/nimruz-caramel2-latents}"
INIT_REPO="${INIT_REPO:-xmanii/pashmak-2-r4-overnight}"
INIT_CKPT="${INIT_CKPT:-checkpoints/ckpt_step_010444.safetensors}"
OUT_REPO="${OUT_REPO:-xmanii/pashmak-25-ckpts}"
G2P_MODEL="${G2P_MODEL:-Reza2kn/negara-g2p-clean-v7.1}"   # Swap to xmanii/nimruz-g2p-v2 once trained

STAGE2A_STEPS="${STAGE2A_STEPS:-10000}"
STAGE2B_STEPS="${STAGE2B_STEPS:-2500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"    # eff_bs = 16
STUDIO_MIN_HNR="${STUDIO_MIN_HNR:-0.65}"

WORK="${WORK:-/tmp/pashmak25}"
WEIGHTS_DIR="${WORK}/weights/caramel-2"
G2P_DIR="${WORK}/weights/g2p"
DATA_DIR="${WORK}/latents"
INIT_DIR="${WORK}/init_ckpt"
OUT_2A="${WORK}/ckpts_stage2a"
OUT_2B="${WORK}/ckpts_stage2b"

mkdir -p "${WEIGHTS_DIR}" "${G2P_DIR}" "${DATA_DIR}" "${INIT_DIR}" "${OUT_2A}" "${OUT_2B}"

echo "=== 1. Installing pinned dependencies ==="
pip -q install -U "huggingface_hub>=0.27" safetensors "tokenizers==0.22.2" "transformers==4.57.6" "scipy>=1.16.0" soundfile pyarrow bitsandbytes

echo "=== 2. Downloading base Caramel-2, G2P frontend, init checkpoint, and latent shards ==="
hf download naklecha/caramel-2 --local-dir "${WEIGHTS_DIR}"
hf download "${G2P_MODEL}" --local-dir "${G2P_DIR}"
hf download "${INIT_REPO}" "${INIT_CKPT}" --local-dir "${INIT_DIR}"
hf download "${DATASET_REPO}" --repo-type dataset --local-dir "${DATA_DIR}" --exclude "ref_clips/*"

echo "=== 3. Generating R5 / G2P-v2 phoneme sidecar ==="
PHONEME_MAP="${DATA_DIR}/phonemes_pashmak25_r5.jsonl"
python -m data.phonemize_manifests \
  --data-dir "${DATA_DIR}" \
  --negara-dir "${G2P_DIR}" \
  --out "${PHONEME_MAP}" \
  --device cuda \
  --batch-size 128

echo "=== 4. Stage 2A: Warm-start from ${INIT_CKPT} (+ feat_encoder LoRA) ==="
python -m train.train_caramel \
  --weights-dir "${WEIGHTS_DIR}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_2A}" \
  --precision bf16 \
  --full-base-lm \
  --lora-feat-encoder \
  --text-mode phoneme \
  --phoneme-map "${PHONEME_MAP}" \
  --coverage \
  --validation-per-source 32 \
  --init-from "${INIT_DIR}/${INIT_CKPT}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-steps "${STAGE2A_STEPS}" \
  --warmup-steps 200 \
  --lr 3.5e-5 \
  --min-lr 8e-6 \
  --embed-lr-mult 1.5 \
  --grad-checkpoint \
  --use-8bit-adam \
  --save-every 1000 \
  --push-to-hub "${OUT_REPO}"

LATEST_2A=$(ls -1 "${OUT_2A}/checkpoints"/ckpt_step_*.safetensors | sort | tail -n 1)
echo "=== 5. Stage 2B: Studio Polish Cooldown (--min-hnr ${STUDIO_MIN_HNR}) from ${LATEST_2A} ==="
python -m train.train_caramel \
  --weights-dir "${WEIGHTS_DIR}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_2B}" \
  --precision bf16 \
  --full-base-lm \
  --lora-feat-encoder \
  --text-mode phoneme \
  --phoneme-map "${PHONEME_MAP}" \
  --coverage \
  --min-hnr "${STUDIO_MIN_HNR}" \
  --init-from "${LATEST_2A}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-steps "${STAGE2B_STEPS}" \
  --warmup-steps 100 \
  --lr 1.0e-5 \
  --min-lr 1.0e-6 \
  --embed-lr-mult 1.0 \
  --grad-checkpoint \
  --use-8bit-adam \
  --save-every 500 \
  --push-to-hub "${OUT_REPO}"

echo "=== Pashmak-2.5 Stage 2A + 2B complete! Checkpoints backed up in private repo ${OUT_REPO} ==="
