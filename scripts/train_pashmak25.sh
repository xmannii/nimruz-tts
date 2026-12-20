#!/usr/bin/env bash
# Pashmak-2.5 Two-Stage Launcher (Warm-Start from Pashmak-2 step 10,444 -> Studio Polish Cooldown)
#
# Designed for a single 24 GB RTX 4090 / A100 (BF16 native, ~$0.50/hr) or multi-session GPU pod.
#
# Stage 2A: Warm-start from Pashmak-2 step 10,444 (auto-merging its 112 acoustic LoRAs) and unfreeze
#           ALL 1.10B parameters (--full-model: base_lm + residual_lm + LocDiT + feat_encoder) across 170h-220h+ clean Persian.
# Stage 2B: Studio Polish Cooldown on ONLY high-HNR studio-clean clips (--min-hnr 0.72, lr 8e-6 -> 1e-6).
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
G2P_MODEL="${G2P_MODEL:-xmanii/nimruz-g2p-v3}"

STAGE2A_STEPS="${STAGE2A_STEPS:-12000}"
STAGE2B_STEPS="${STAGE2B_STEPS:-1000}"   # Start with 1,000-step cooldown and evaluate before extending to 2,500-3,000
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"    # eff_bs = 16
STAGE2A_MIN_HNR="${STAGE2A_MIN_HNR:-0.70}"              # Drop noisy bottom ~60% of crowd-mic CV22 / YouTube YODAS2 (keeps 101.8h clean Persian)
STUDIO_MIN_HNR="${STUDIO_MIN_HNR:-0.75}"                # Stage 2B studio-only polish (~80.2h)
STUDIO_MAX_SPK_SHARE="${STUDIO_MAX_SPK_SHARE:-0.15}"    # Prevent single-speaker Mana dominance in Stage 2B
MODE="${MODE:-pilot}"            # pilot (100-step VRAM gate + 1k full pilot) | full (Stage 2A + 2B)
RUN_HYBRID_PILOT="${RUN_HYBRID_PILOT:-0}"               # Set 1 to also run 1k hybrid on this pod (0 when already run free on Kaggle)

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

echo "=== 3. Verifying / generating Nimruz G2P-v3 phoneme sidecar (reuses cached Hub sidecar if present) ==="
PHONEME_MAP="${DATA_DIR}/phonemes_pashmak25_g2pv3.jsonl"
if [[ -s "${PHONEME_MAP}" ]]; then
  echo "Reusing cached Hub sidecar: ${PHONEME_MAP}"
else
  python -m data.phonemize_manifests \
    --data-dir "${DATA_DIR}" \
    --negara-dir "${G2P_DIR}" \
    --out "${PHONEME_MAP}" \
    --phonemize-latin \
    --quarantine-fraction 0.03 \
    --push-to-hub "${DATASET_REPO}" \
    --device cuda \
    --batch-size 128
fi

if [[ "${MODE}" == "pilot" ]]; then
  echo "=== 4A. Controlled 1,000-step Pilot (100-step health gate): FULL 1.1B (--min-hnr ${STAGE2A_MIN_HNR}) ==="
  python -m train.train_caramel \
    --weights-dir "${WEIGHTS_DIR}" \
    --data-dir "${DATA_DIR}" \
    --out-dir "${WORK}/pilot_full_1k" \
    --precision bf16 \
    --full-model \
    --text-mode phoneme \
    --phoneme-map "${PHONEME_MAP}" \
    --coverage \
    --min-hnr "${STAGE2A_MIN_HNR}" \
    --validation-per-source 32 \
    --init-from "${INIT_DIR}/${INIT_CKPT}" \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
    --health-steps 100 \
    --max-steps 1000 \
    --warmup-steps 100 \
    --lr 1.0e-5 \
    --base-lm-lr 5.0e-6 \
    --acoustic-lr 1.0e-5 \
    --feat-enc-lr 5.0e-6 \
    --min-lr 2.0e-6 \
    --embed-lr-mult 1.0 \
    --grad-checkpoint \
    --use-8bit-adam \
    --save-every 500 \
    --push-to-hub "${OUT_REPO}" \
    --hub-prefix "pilot_full"

  if [[ "${RUN_HYBRID_PILOT}" == "1" ]]; then
    echo "=== 4B. Controlled 1,000-step Pilot: HYBRID (--full-base-lm + --lora-feat-encoder, --min-hnr ${STAGE2A_MIN_HNR}) ==="
    python -m train.train_caramel \
      --weights-dir "${WEIGHTS_DIR}" \
      --data-dir "${DATA_DIR}" \
      --out-dir "${WORK}/pilot_hybrid_1k" \
      --precision bf16 \
      --full-base-lm \
      --lora-feat-encoder \
      --text-mode phoneme \
      --phoneme-map "${PHONEME_MAP}" \
      --coverage \
      --min-hnr "${STAGE2A_MIN_HNR}" \
      --validation-per-source 32 \
      --init-from "${INIT_DIR}/${INIT_CKPT}" \
      --batch-size "${BATCH_SIZE}" \
      --grad-accum "${GRAD_ACCUM}" \
      --max-steps 1000 \
      --warmup-steps 100 \
      --lr 1.0e-5 \
      --base-lm-lr 5.0e-6 \
      --acoustic-lr 1.0e-5 \
      --feat-enc-lr 5.0e-6 \
      --min-lr 2.0e-6 \
      --embed-lr-mult 1.0 \
      --grad-checkpoint \
      --use-8bit-adam \
      --save-every 500 \
      --push-to-hub "${OUT_REPO}" \
      --hub-prefix "pilot_hybrid_clean"
  fi

  echo "=== Pilot complete! Compare pilot_full vs pilot_hybrid_clean before launching MODE=full ==="
  exit 0
fi

echo "=== 4. Stage 2A: Full 1.1B BF16 Warm-Start from ${INIT_CKPT} (--min-hnr ${STAGE2A_MIN_HNR}, auto-merges R4 LoRAs) ==="
python -m train.train_caramel \
  --weights-dir "${WEIGHTS_DIR}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_2A}" \
  --precision bf16 \
  --full-model \
  --text-mode phoneme \
  --phoneme-map "${PHONEME_MAP}" \
  --coverage \
  --min-hnr "${STAGE2A_MIN_HNR}" \
  --validation-per-source 32 \
  --init-from "${INIT_DIR}/${INIT_CKPT}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --health-steps 100 \
  --max-steps "${STAGE2A_STEPS}" \
  --warmup-steps 250 \
  --lr 1.0e-5 \
  --base-lm-lr 5.0e-6 \
  --acoustic-lr 1.0e-5 \
  --feat-enc-lr 5.0e-6 \
  --min-lr 1.5e-6 \
  --embed-lr-mult 1.0 \
  --grad-checkpoint \
  --use-8bit-adam \
  --save-every 1000 \
  --push-to-hub "${OUT_REPO}" \
  --hub-prefix "stage2a"

LATEST_2A=$(ls -1 "${OUT_2A}"/ckpt_step_*.safetensors | sort | tail -n 1)
echo "=== 5. Stage 2B: Speaker-Balanced Studio Polish Cooldown (--min-hnr ${STUDIO_MIN_HNR}, --max-speaker-share ${STUDIO_MAX_SPK_SHARE}) ==="
python -m train.train_caramel \
  --weights-dir "${WEIGHTS_DIR}" \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_2B}" \
  --precision bf16 \
  --full-model \
  --text-mode phoneme \
  --phoneme-map "${PHONEME_MAP}" \
  --coverage \
  --min-hnr "${STUDIO_MIN_HNR}" \
  --max-speaker-share "${STUDIO_MAX_SPK_SHARE}" \
  --init-from "${LATEST_2A}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --max-steps "${STAGE2B_STEPS}" \
  --warmup-steps 100 \
  --lr 6.0e-6 \
  --base-lm-lr 3.0e-6 \
  --acoustic-lr 6.0e-6 \
  --feat-enc-lr 3.0e-6 \
  --min-lr 1.0e-6 \
  --embed-lr-mult 1.0 \
  --grad-checkpoint \
  --use-8bit-adam \
  --save-every 500 \
  --push-to-hub "${OUT_REPO}" \
  --hub-prefix "stage2b"

echo "=== Pashmak-2.5 Stage 2A + 2B complete! Checkpoints backed up in private repo ${OUT_REPO} ==="
