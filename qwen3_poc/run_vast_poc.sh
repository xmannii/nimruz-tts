#!/usr/bin/env bash
# End-to-end Qwen3-TTS-12Hz-1.7B-Base Raw-Persian (Zero-G2P) POC runner for Vast.ai RTX 4090 (24 GB).
# Budget target: ~$1.50 - $2.00 total on a $0.35/hr RTX 4090 (~4h total).
#
# Usage (inside tmux on Vast.ai):
#   export HF_TOKEN="hf_..."
#   bash qwen3_poc/run_vast_poc.sh

set -euo pipefail

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: export HF_TOKEN=... before running (needed for private xmanii/pashmak-podcast-studio & upload)."
  exit 1
fi

WORK_DIR="${WORK_DIR:-/workspace/qwen3_poc_run}"
QWEN_REPO="${WORK_DIR}/Qwen3-TTS"
DATA_DIR="${WORK_DIR}/data"
OUT_DIR="${WORK_DIR}/ckpts"
EVAL_DIR="${WORK_DIR}/eval"
HUB_REPO="${HUB_REPO:-xmanii/qwen3-tts-fa-poc}"
MAX_STEPS="${MAX_STEPS:-2500}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LR="${LR:-5e-6}"

mkdir -p "${WORK_DIR}"
echo "=== [1/6] Installing Qwen3-TTS & training dependencies ==="
pip install -q --upgrade pip
pip install -q "huggingface_hub>=0.27" "transformers>=4.51" "bitsandbytes>=0.45" "soundfile" "scipy" "requests" "accelerate" "sox"

if [[ ! -d "${QWEN_REPO}" ]]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-TTS.git "${QWEN_REPO}"
fi
pip install -q -e "${QWEN_REPO}"

echo "=== [2/6] Preparing spike-filtered 24 kHz studio Persian + 12Hz audio codes ==="
PYTHONPATH=. python -m qwen3_poc.prepare_data \
  --podcast-repo xmanii/pashmak-podcast-studio \
  --latents-repo xmanii/nimruz-caramel2-latents \
  --out-dir "${DATA_DIR}" \
  --download-dir "${WORK_DIR}/raw_tmp" \
  --encode-batch-size 32 \
  --max-rms-range-db 13.5 \
  --max-f0-ratio 1.75

echo "=== [3/6] Running Zero-Shot Baseline (before SFT) ==="
PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
  --model-path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --refs-json "${DATA_DIR}/eval_refs.json" \
  --out-dir "${EVAL_DIR}/baseline" \
  --language Auto \
  --max-refs 2 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir eval_baseline

echo "=== [4/6] Preflight check (shapes, Persian lang ID, alignment, VRAM) ==="
PYTHONPATH=. python -m qwen3_poc.train_qwen3_fa \
  --qwen3-repo-dir "${QWEN_REPO}" \
  --base-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --train-jsonl "${DATA_DIR}/train_codes.jsonl" \
  --val-jsonl "${DATA_DIR}/val_codes.jsonl" \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --preflight-only

echo "=== [5/6] Full Talker SFT (code_predictor FROZEN, warm-started Persian ID, ${MAX_STEPS} steps) ==="
PYTHONPATH=. python -m qwen3_poc.train_qwen3_fa \
  --qwen3-repo-dir "${QWEN_REPO}" \
  --base-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --train-jsonl "${DATA_DIR}/train_codes.jsonl" \
  --val-jsonl "${DATA_DIR}/val_codes.jsonl" \
  --out-dir "${OUT_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --lr "${LR}" \
  --min-lr 5e-7 \
  --warmup-steps 150 \
  --eval-every 500 \
  --save-every 500 \
  --push-to-hub "${HUB_REPO}"

echo "=== [6/6] Evaluating Best POC Checkpoint on Raw Persian (ZERO G2P) ==="
PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
  --model-path "${OUT_DIR}/best" \
  --refs-json "${DATA_DIR}/eval_refs.json" \
  --out-dir "${EVAL_DIR}/poc_best" \
  --language Persian \
  --max-refs 2 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir eval_poc_best

echo "=== ALL DONE! Eval WAVs & best checkpoint uploaded to private ${HUB_REPO}. Remember to DESTROY the Vast.ai instance! ==="
