#!/usr/bin/env bash
# Pashmak-3 Controlled RTX 4090 Acoustic Pilot (1-hour capped, ~$0.40 compute)
# Matches Kaggle Notebook 07 (same merged R4 10,444, HNR>=0.70, validation-per-source 32,
# effective batch 16, cached phonemes_pashmak25_g2pv3.jsonl, frozen feat_encoder) while
# unfreezing FULL base_lm + residual_lm + LocDiT in BF16 + FP32 master + 8-bit AdamW.
#
# Usage (ONLY after Kaggle Arm A vs Arm C verdict & explicit user approval):
#   HF_TOKEN=... CONTINUATION_PROB=0.80 MODE=smoke bash scripts/train_pashmak3_4090.sh
#   HF_TOKEN=... CONTINUATION_PROB=0.80 MODE=pilot bash scripts/train_pashmak3_4090.sh
set -euo pipefail

: "${HF_TOKEN:?Set HF_TOKEN (write token for private xmanii repos)}"
MODE="${MODE:-smoke}"                      # smoke (100 steps) or pilot (1000 steps)
CONTINUATION_PROB="${CONTINUATION_PROB:-0.80}"  # match Kaggle Stage 1 winner (0.80 or 0.0)
MAX_HOURS="${MAX_HOURS:-0.90}"             # hard cap inside a 1-hour rental
WORK_DIR="${WORK_DIR:-/tmp/p3_4090}"
OUT_REPO="${OUT_REPO:-xmanii/pashmak-3-ckpts}"

if [ "$MODE" = "smoke" ]; then
  MAX_STEPS=100
  HUB_PREFIX="pilot_4090_full_frozen_fe_smoke"
  RUN_ID="pashmak3-4090-full-frozen-fe-smoke-v1"
  FIRST_SAVE=100
  SAVE_EVERY=100
elif [ "$MODE" = "pilot" ]; then
  MAX_STEPS=1000
  HUB_PREFIX="pilot_4090_full_frozen_fe"
  RUN_ID="pashmak3-4090-full-frozen-fe-v1"
  FIRST_SAVE=250
  SAVE_EVERY=500
else
  echo "Unknown MODE=$MODE (expected 'smoke' or 'pilot')" >&2
  exit 1
fi

mkdir -p "$WORK_DIR/weights/caramel-2" "$WORK_DIR/weights/pashmak2_10444" "$WORK_DIR/init_ckpt" "$WORK_DIR/latents" "$WORK_DIR/out/$HUB_PREFIX"

if [ ! -f "$WORK_DIR/weights/pashmak2_10444/model.safetensors" ]; then
  hf download naklecha/caramel-2 --local-dir "$WORK_DIR/weights/caramel-2"
  hf download xmanii/pashmak-2-r4-overnight checkpoints/ckpt_step_010444.safetensors checkpoints/ckpt_step_010444.json --local-dir "$WORK_DIR/init_ckpt"
  python -m train.export_mlx \
    --weights-dir "$WORK_DIR/weights/caramel-2" \
    --checkpoints "$WORK_DIR/init_ckpt/checkpoints/ckpt_step_010444.safetensors:1.0" \
    --out-dir "$WORK_DIR/weights/pashmak2_10444"
fi

if [ ! -f "$WORK_DIR/latents/phonemes_pashmak25_g2pv3.jsonl" ]; then
  hf download xmanii/nimruz-caramel2-latents --repo-type dataset --local-dir "$WORK_DIR/latents" --exclude "ref_clips/*"
fi

echo "Launching RTX 4090 $MODE ($RUN_ID) | continuation_prob=$CONTINUATION_PROB | max_steps=$MAX_STEPS | max_hours=$MAX_HOURS"
python -m train.train_caramel \
  --weights-dir "$WORK_DIR/weights/pashmak2_10444" \
  --data-dir "$WORK_DIR/latents" \
  --out-dir "$WORK_DIR/out/$HUB_PREFIX" \
  --precision bf16 \
  --full-model \
  --freeze-feat-encoder \
  --text-mode phoneme \
  --phoneme-map "$WORK_DIR/latents/phonemes_pashmak25_g2pv3.jsonl" \
  --coverage \
  --min-hnr 0.70 \
  --max-total-len 640 \
  --continuation-prob "$CONTINUATION_PROB" \
  --max-prev-patches 64 \
  --max-adjacent-gap-sec 2.5 \
  --validation-per-source 32 \
  --batch-size 2 \
  --grad-accum 8 \
  --health-steps 20 \
  --run-id "$RUN_ID" \
  --max-steps "$MAX_STEPS" \
  --schedule-steps 4000 \
  --warmup-steps 100 \
  --lr 1.0e-5 \
  --base-lm-lr 5.0e-6 \
  --acoustic-lr 1.0e-5 \
  --min-lr 1.5e-6 \
  --embed-lr-mult 1.0 \
  --grad-checkpoint \
  --use-8bit-adam \
  --first-save "$FIRST_SAVE" \
  --save-every "$SAVE_EVERY" \
  --max-hours "$MAX_HOURS" \
  --push-to-hub "$OUT_REPO" \
  --hub-prefix "$HUB_PREFIX"
