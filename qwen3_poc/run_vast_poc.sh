#!/usr/bin/env bash
# End-to-end Qwen3-TTS-12Hz-1.7B-Base Raw-Persian (Zero-G2P) POC runner for Vast.ai RTX 4090 (24 GB).
# Verified speed: 0.85 s/step at eff_bs=16 (batch=4 x grad_accum=4) -> ~35 min for 2,500 steps (~$0.35 total!).
#
# Usage (inside tmux on Vast.ai):
#   export HF_TOKEN="hf_..."
#   bash qwen3_poc/run_vast_poc.sh

set -euo pipefail

if [[ -d "/venv/main/bin" ]]; then
  export PATH="/venv/main/bin:${PATH}"
fi
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
if [[ -z "${HF_TOKEN:-}" && -f "${HF_HOME}/token" ]]; then
  export HF_TOKEN="$(cat "${HF_HOME}/token")"
fi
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
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LR="${LR:-5e-6}"
RUN_BASELINE="${RUN_BASELINE:-0}"

mkdir -p "${WORK_DIR}"
echo "=== [1/5] Installing Qwen3-TTS & training dependencies ==="
pip install -q "huggingface_hub>=0.27" "transformers>=4.51" "bitsandbytes>=0.45" "soundfile" "scipy" "requests" "accelerate" "safetensors"

if [[ ! -d "${QWEN_REPO}" ]]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-TTS.git "${QWEN_REPO}"
fi
pip install -q --no-build-isolation -e "${QWEN_REPO}"

echo "=== [2/5] Preparing spike-filtered 24 kHz studio Persian + 12Hz audio codes ==="
PYTHONPATH=. python -m qwen3_poc.prepare_data \
  --podcast-repo xmanii/pashmak-podcast-studio \
  --latents-repo xmanii/nimruz-caramel2-latents \
  --out-dir "${DATA_DIR}" \
  --download-dir "${WORK_DIR}/raw_tmp" \
  --download-workers 16 \
  --encode-batch-size 32 \
  --max-rms-range-db 12.0 \
  --max-f0-ratio 2.6

if [[ "${RUN_BASELINE}" == "1" ]]; then
  echo "=== [Optional] Running Zero-Shot Baseline (before SFT) ==="
  PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
    --model-path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --refs-json "${DATA_DIR}/eval_refs.json" \
    --out-dir "${EVAL_DIR}/baseline" \
    --language Auto \
    --max-refs 2 \
    --push-to-hub "${HUB_REPO}" \
    --hub-subdir eval_baseline
fi

echo "=== [3/5] Preflight check (shapes, Persian ID, alignment, VRAM, AND safetensors save) ==="
PYTHONPATH=. python -m qwen3_poc.train_qwen3_fa \
  --qwen3-repo-dir "${QWEN_REPO}" \
  --base-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --train-jsonl "${DATA_DIR}/train_codes.jsonl" \
  --val-jsonl "${DATA_DIR}/val_codes.jsonl" \
  --out-dir "${OUT_DIR}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --preflight-only

echo "=== [4/5] Full Talker SFT (code_predictor FROZEN, warm-started Persian ID, ${MAX_STEPS} steps) ==="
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
  --save-every 1000 \
  --push-to-hub "${HUB_REPO}"

echo "=== [5/5] Evaluating Best POC Checkpoint on Raw Persian (ZERO G2P) ==="
PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
  --model-path "${OUT_DIR}/best" \
  --refs-json "${DATA_DIR}/eval_refs.json" \
  --out-dir "${EVAL_DIR}/poc_best" \
  --language Persian \
  --max-refs 2 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir eval_poc_best

echo "=== ALL DONE! Eval WAVs & best checkpoint uploaded to private ${HUB_REPO}. ==="
