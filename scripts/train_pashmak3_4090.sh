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
MODE="${MODE:-pilot}"                           # main (full Pashmak-3 run), pilot (1000 steps), mana_history (2000 steps), or smoke (100 steps)
CONTINUATION_PROB="${CONTINUATION_PROB:-0.80}"  # match Arm C (0.80) or control (0.0)
CONTINUATION_SOURCES="${CONTINUATION_SOURCES:-}" # empty = Arm C mixed 9,544 pairs; auto 'mana' for MODE=mana_history|main
MAX_SPEAKER_SHARE="${MAX_SPEAKER_SHARE:-}"      # post-cap single-speaker share (auto 0.30 for MODE=main)
ALLOWLIST_PATH="${ALLOWLIST_PATH:-}"            # optional audited private allowlist JSONL
FROZEN_VAL_PATH="${FROZEN_VAL_PATH:-}"          # required whenever ALLOWLIST_PATH is set
PHONEME_FILE="${PHONEME_FILE:-}"                # filename inside $LATENTS_DIR (auto v2 for MODE=main)
DATA_REV="${DATA_REV:-}"                        # pinned HF dataset revision SHA (auto e3615599 for MODE=main)
EXPECTED_SHARDS="${EXPECTED_SHARDS:-}"          # shard count guard (auto 308 for MODE=main)
POLISH_STEPS="${POLISH_STEPS:-0}"               # hold automatic polish by default; only set >0 after auditioning main_v1
MAX_HOURS="${MAX_HOURS:-0.90}"                  # hard training cap inside rental budget
WORK_DIR="${WORK_DIR:-/tmp/p3_4090}"
OUT_REPO="${OUT_REPO:-xmanii/pashmak-3-ckpts}"
SKIP_PIP="${SKIP_PIP:-0}"

echo "=== Pashmak-3 RTX 4090 Launcher ==="
date -u "+UTC start: %Y-%m-%d %H:%M:%S UTC"
git rev-parse --short HEAD 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ "$SKIP_PIP" != "1" ]; then
  if ! python -c "import bitsandbytes, huggingface_hub, safetensors, tokenizers, transformers, scipy, soundfile" 2>/dev/null; then
    echo "Installing pinned training dependencies..."
    pip -q install -U "huggingface_hub>=0.27" safetensors "tokenizers==0.22.2" "transformers==4.57.6" "scipy>=1.16.0" soundfile pyarrow bitsandbytes
  fi
fi

ARCH_ARGS=(--full-model --freeze-feat-encoder)
LR="${LR:-1.0e-5}"
BASE_LM_LR="${BASE_LM_LR:-5.0e-6}"
ACOUSTIC_LR="${ACOUSTIC_LR:-1.0e-5}"
MIN_LR="${MIN_LR:-1.5e-6}"
SCHEDULE_STEPS="${SCHEDULE_STEPS:-4000}"
if [ "$MODE" = "smoke" ]; then
  MAX_STEPS="${MAX_STEPS:-100}"
  HUB_PREFIX="${HUB_PREFIX:-pilot_4090_full_frozen_fe_smoke}"
  RUN_ID="${RUN_ID:-pashmak3-4090-full-frozen-fe-smoke-v1}"
  FIRST_SAVE=100
  SAVE_EVERY=100
elif [ "$MODE" = "pilot" ]; then
  MAX_STEPS="${MAX_STEPS:-1000}"
  HUB_PREFIX="${HUB_PREFIX:-pilot_4090_full_frozen_fe}"
  RUN_ID="${RUN_ID:-pashmak3-4090-full-frozen-fe-v1}"
  FIRST_SAVE=250
  SAVE_EVERY=500
elif [ "$MODE" = "mana_history" ]; then
  MAX_STEPS="${MAX_STEPS:-2000}"
  HUB_PREFIX="${HUB_PREFIX:-arm_c_mana_history_v1}"
  RUN_ID="${RUN_ID:-pashmak3-arm-c-mana-history-v1}"
  FIRST_SAVE=100
  SAVE_EVERY=500
  CONTINUATION_SOURCES="${CONTINUATION_SOURCES:-mana}"
  ARCH_ARGS=(--full-base-lm --lora-r 64 --lora-alpha 64 --lora-dropout 0.05)
elif [ "$MODE" = "main" ]; then
  MAX_STEPS="${MAX_STEPS:-10000}"
  SCHEDULE_STEPS="${SCHEDULE_STEPS_MAIN:-$MAX_STEPS}"
  MAX_HOURS="${MAX_HOURS_MAIN:-5.2}"
  HUB_PREFIX="${HUB_PREFIX:-pashmak3_main_v1}"
  RUN_ID="${RUN_ID:-pashmak3-main-4090-v1}"
  FIRST_SAVE=250
  SAVE_EVERY=500
  CONTINUATION_SOURCES="${CONTINUATION_SOURCES:-mana}"
  MAX_SPEAKER_SHARE="${MAX_SPEAKER_SHARE:-0.30}"
  DATA_REV="${DATA_REV:-e361559978625c5b7ea37b24f587876ba8a57414}"
  EXPECTED_SHARDS="${EXPECTED_SHARDS:-308}"
  PHONEME_FILE="${PHONEME_FILE:-phonemes_pashmak3_g2pv3_v2.jsonl}"
  LR="${LR_MAIN:-5.0e-6}"
  BASE_LM_LR="${BASE_LM_LR_MAIN:-5.0e-6}"
  ACOUSTIC_LR="${ACOUSTIC_LR_MAIN:-4.0e-6}"
  MIN_LR="${MIN_LR_MAIN:-8.0e-7}"
else
  echo "Unknown MODE=$MODE (expected 'main', 'pilot', 'mana_history', or 'smoke')" >&2
  exit 1
fi
DATA_REV="${DATA_REV:-14a2ba1b60f06dd871ba24b5d54902ed578595cf}"
EXPECTED_SHARDS="${EXPECTED_SHARDS:-258}"
PHONEME_FILE="${PHONEME_FILE:-phonemes_pashmak25_g2pv3.jsonl}"
LATENTS_DIR="$WORK_DIR/latents_${DATA_REV:0:8}"
if [ "$MODE" = "main" ]; then
  ALLOWLIST_PATH="${ALLOWLIST_PATH:-$LATENTS_DIR/allowlist_neyshekar_v1.jsonl}"
  FROZEN_VAL_PATH="${FROZEN_VAL_PATH:-$LATENTS_DIR/validation_frozen.jsonl}"
fi

mkdir -p "$WORK_DIR/weights/caramel-2" "$WORK_DIR/weights/pashmak2_10444" "$WORK_DIR/init_ckpt" "$LATENTS_DIR" "$WORK_DIR/out/$HUB_PREFIX"

if [ ! -f "$WORK_DIR/weights/pashmak2_10444/model.safetensors" ]; then
  hf download naklecha/caramel-2 --local-dir "$WORK_DIR/weights/caramel-2"
  hf download xmanii/pashmak-2-r4-overnight checkpoints/ckpt_step_010444.safetensors checkpoints/ckpt_step_010444.json --local-dir "$WORK_DIR/init_ckpt"
  python -m train.export_mlx \
    --weights-dir "$WORK_DIR/weights/caramel-2" \
    --checkpoints "$WORK_DIR/init_ckpt/checkpoints/ckpt_step_010444.safetensors:1.0" \
    --out-dir "$WORK_DIR/weights/pashmak2_10444"
fi

SHARD_COUNT=$(find "$LATENTS_DIR" -maxdepth 1 -type f -name 'shard_*.pt' | wc -l | tr -d ' ')
if [ "$SHARD_COUNT" != "$EXPECTED_SHARDS" ] || [ ! -f "$LATENTS_DIR/$PHONEME_FILE" ]; then
  echo "Downloading pinned private dataset rev $DATA_REV -> $LATENTS_DIR (expect $EXPECTED_SHARDS shards)..."
  hf download xmanii/nimruz-caramel2-latents --repo-type dataset --revision "$DATA_REV" --local-dir "$LATENTS_DIR" --exclude "ref_clips/*"
fi
SHARD_COUNT=$(find "$LATENTS_DIR" -maxdepth 1 -type f -name 'shard_*.pt' | wc -l | tr -d ' ')
if [ "$SHARD_COUNT" != "$EXPECTED_SHARDS" ]; then
  echo "ERROR: Expected $EXPECTED_SHARDS shards in $LATENTS_DIR (rev $DATA_REV), found $SHARD_COUNT" >&2
  exit 1
fi
[ -f "$LATENTS_DIR/$PHONEME_FILE" ] || { echo "ERROR: Missing $LATENTS_DIR/$PHONEME_FILE" >&2; exit 1; }
python -c "import os; from huggingface_hub import HfApi; api=HfApi(token=os.environ['HF_TOKEN']); api.create_repo('$OUT_REPO', repo_type='model', private=True, exist_ok=True); assert api.model_info('$OUT_REPO').private; info=api.dataset_info('xmanii/nimruz-caramel2-latents', revision='$DATA_REV'); assert info.private and info.sha=='$DATA_REV'; print('Verified private dataset rev:', info.sha, '| local shards:', $SHARD_COUNT)"

CONT_SRC_ARGS=()
if [ -n "$CONTINUATION_SOURCES" ]; then
  CONT_SRC_ARGS=(--continuation-sources "$CONTINUATION_SOURCES")
fi
EXTRA_DATA_ARGS=()
if [ -n "$MAX_SPEAKER_SHARE" ]; then
  EXTRA_DATA_ARGS+=(--max-speaker-share "$MAX_SPEAKER_SHARE")
fi
if [ -n "$ALLOWLIST_PATH" ]; then
  : "${FROZEN_VAL_PATH:?ALLOWLIST_PATH requires FROZEN_VAL_PATH}"
  EXTRA_DATA_ARGS+=(--allowlist "$ALLOWLIST_PATH" --frozen-val "$FROZEN_VAL_PATH")
elif [ -n "$FROZEN_VAL_PATH" ]; then
  EXTRA_DATA_ARGS+=(--frozen-val "$FROZEN_VAL_PATH")
fi

echo "Launching RTX 4090 $MODE ($RUN_ID) | rev=${DATA_REV:0:8} ($SHARD_COUNT shards) | continuation_prob=$CONTINUATION_PROB | continuation_sources=${CONTINUATION_SOURCES:-all} | max_speaker_share=${MAX_SPEAKER_SHARE:-off} | max_steps=$MAX_STEPS/$SCHEDULE_STEPS | lrs=$BASE_LM_LR/$ACOUSTIC_LR | max_hours=$MAX_HOURS"
python -m train.train_caramel \
  --weights-dir "$WORK_DIR/weights/pashmak2_10444" \
  --data-dir "$LATENTS_DIR" \
  --out-dir "$WORK_DIR/out/$HUB_PREFIX" \
  --precision bf16 \
  "${ARCH_ARGS[@]}" \
  --text-mode phoneme \
  --phoneme-map "$LATENTS_DIR/$PHONEME_FILE" \
  --coverage \
  --min-hnr 0.70 \
  --max-total-len 640 \
  --continuation-prob "$CONTINUATION_PROB" \
  "${CONT_SRC_ARGS[@]}" \
  "${EXTRA_DATA_ARGS[@]}" \
  --max-prev-patches 64 \
  --max-adjacent-gap-sec 2.5 \
  --validation-per-source 32 \
  --batch-size 2 \
  --grad-accum 8 \
  --health-steps 20 \
  --run-id "$RUN_ID" \
  --max-steps "$MAX_STEPS" \
  --schedule-steps "$SCHEDULE_STEPS" \
  --warmup-steps 100 \
  --lr "$LR" \
  --base-lm-lr "$BASE_LM_LR" \
  --acoustic-lr "$ACOUSTIC_LR" \
  --min-lr "$MIN_LR" \
  --embed-lr-mult 1.0 \
  --grad-checkpoint \
  --use-8bit-adam \
  --first-save "$FIRST_SAVE" \
  --save-every "$SAVE_EVERY" \
  --max-hours "$MAX_HOURS" \
  --push-to-hub "$OUT_REPO" \
  --hub-prefix "$HUB_PREFIX"

if [ "$MODE" = "main" ] && [ "${POLISH_STEPS:-0}" -gt 0 ]; then
  FINAL_TAG=$(printf 'ckpt_step_%06d' "$MAX_STEPS")
  MAIN_CKPT="$WORK_DIR/out/$HUB_PREFIX/${FINAL_TAG}.safetensors"
  MAIN_JSON="$WORK_DIR/out/$HUB_PREFIX/${FINAL_TAG}.json"
  if [ ! -f "$MAIN_CKPT" ] || [ ! -f "$MAIN_JSON" ]; then
    echo "ERROR: Exact final checkpoint pair $MAIN_CKPT + .json not found; refusing to polish a partial run." >&2
    exit 1
  fi
  python -c "import json, os; from huggingface_hub import HfApi; meta=json.loads(open('$MAIN_JSON').read()); assert meta.get('step')==$MAX_STEPS and meta.get('run_id')=='$RUN_ID', meta; files={s.rfilename for s in HfApi(token=os.environ['HF_TOKEN']).model_info('$OUT_REPO').siblings}; assert '$HUB_PREFIX/${FINAL_TAG}.safetensors' in files and '$HUB_PREFIX/${FINAL_TAG}.json' in files, 'Final checkpoint missing on Hub'; print('Verified exact final checkpoint pair locally and on private Hub:', meta['step'], meta['run_id'])"
  POLISH_PREFIX="${POLISH_PREFIX:-pashmak3_polish_v1}"
  POLISH_RUN_ID="${POLISH_RUN_ID:-pashmak3-polish-4090-v1}"
  POLISH_MAX_HOURS="${POLISH_MAX_HOURS:-1.4}"
  mkdir -p "$WORK_DIR/out/$POLISH_PREFIX"
  echo "=== Stage 2: Strict Studio Polish Cooldown ($POLISH_RUN_ID, $POLISH_STEPS steps from $MAIN_CKPT; no sub-0.70 allowlist) ==="
  python -m train.train_caramel \
    --weights-dir "$WORK_DIR/weights/pashmak2_10444" \
    --init-from "$MAIN_CKPT" \
    --data-dir "$LATENTS_DIR" \
    --out-dir "$WORK_DIR/out/$POLISH_PREFIX" \
    --precision bf16 \
    "${ARCH_ARGS[@]}" \
    --text-mode phoneme \
    --phoneme-map "$LATENTS_DIR/$PHONEME_FILE" \
    --coverage \
    --min-hnr 0.70 \
    --exclude-sources yodas2_sidon,cv22_sidon,nava_yt \
    --frozen-val "$FROZEN_VAL_PATH" \
    --max-speaker-share "$MAX_SPEAKER_SHARE" \
    --max-total-len 640 \
    --continuation-prob "$CONTINUATION_PROB" \
    "${CONT_SRC_ARGS[@]}" \
    --max-prev-patches 64 \
    --max-adjacent-gap-sec 2.5 \
    --validation-per-source 32 \
    --batch-size 2 \
    --grad-accum 8 \
    --health-steps 20 \
    --run-id "$POLISH_RUN_ID" \
    --max-steps "$POLISH_STEPS" \
    --schedule-steps "$POLISH_STEPS" \
    --warmup-steps 50 \
    --lr 2.0e-6 \
    --base-lm-lr 2.0e-6 \
    --acoustic-lr 1.5e-6 \
    --min-lr 4.0e-7 \
    --embed-lr-mult 1.0 \
    --grad-checkpoint \
    --use-8bit-adam \
    --first-save 500 \
    --save-every 500 \
    --max-hours "$POLISH_MAX_HOURS" \
    --push-to-hub "$OUT_REPO" \
    --hub-prefix "$POLISH_PREFIX"
fi

date -u "+UTC finished: %Y-%m-%d %H:%M:%S UTC"
echo "DONE! Verify latest checkpoint pair in $OUT_REPO/$HUB_PREFIX and DESTROY this Vast.ai instance immediately."
