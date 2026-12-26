#!/usr/bin/env bash
# Qwen3-TTS Research Run #1 (Exp1): ~80h multi-corpus Iranian Persian (Owned + CC0-1.0)
# Designed strictly for ~$1.23 Vast.ai balance (~1h 50m on a $0.35-$0.40/hr RTX 4090 = ~$0.75!).
#
# Pipeline:
#   [1/6] Install deps + clone QwenLM/Qwen3-TTS
#   [2/6] Pull POC best checkpoint (xmanii/qwen3-tts-fa-poc/best) for instant warm resume
#   [3/6] Prepare ~80h 12Hz codes: pc_batch01 (18.6h) + Mana-TTS (20 parts ~28h) + Neyshekar (16 parts ~35h)
#   [4/6] Stage 1 (6,500 steps @ lr=1.2e-5, code_predictor FROZEN, balanced 45/30/25 mix) -> upload stage1_best
#   [5/6] Stage 2 (800 steps @ lr=1.5e-6, code_predictor GENTLY UNFROZEN on pure studio ONLY) -> upload stage2_polish
#   [6/6] Evaluate BOTH stage1_best & stage2_polish (with number expansion!) -> upload WAVs to private xmanii/qwen3-tts-fa-exp1

set -euo pipefail

if [[ -d "/venv/main/bin" ]]; then
  export PATH="/venv/main/bin:${PATH}"
fi
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
if [[ -z "${HF_TOKEN:-}" && -f "${HF_HOME}/token" ]]; then
  export HF_TOKEN="$(cat "${HF_HOME}/token")"
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: export HF_TOKEN=... before running."
  exit 1
fi

WORK_DIR="${WORK_DIR:-/workspace/qwen3_exp1}"
QWEN_REPO="${WORK_DIR}/Qwen3-TTS"
DATA_DIR="${WORK_DIR}/data"
INIT_DIR="${WORK_DIR}/init_poc_best"
S1_DIR="${WORK_DIR}/ckpts_stage1"
S2_DIR="${WORK_DIR}/ckpts_stage2"
EVAL_DIR="${WORK_DIR}/eval"
HUB_REPO="${HUB_REPO:-xmanii/qwen3-tts-fa-exp1}"
S1_STEPS="${S1_STEPS:-6500}"
S2_STEPS="${S2_STEPS:-800}"

mkdir -p "${WORK_DIR}"
echo "=== [1/6] Installing Qwen3-TTS & multi-corpus deps ==="
pip install -q "huggingface_hub>=0.27" "transformers>=4.51" "bitsandbytes>=0.45" "soundfile" "scipy" "requests" "accelerate" "safetensors" "pyarrow"

if [[ ! -d "${QWEN_REPO}" ]]; then
  git clone --depth 1 https://github.com/QwenLM/Qwen3-TTS.git "${QWEN_REPO}"
fi
pip install -q --no-build-isolation -e "${QWEN_REPO}"

echo "=== [2/6] Pulling warm-start POC best checkpoint from xmanii/qwen3-tts-fa-poc/best ==="
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='xmanii/qwen3-tts-fa-poc',
    repo_type='model',
    local_dir='${INIT_DIR}',
    allow_patterns=['best/*', 'best/**/*'],
)
print('Warm-start POC checkpoint ready at ${INIT_DIR}/best')
"

echo "=== [3/6] Streaming ~80h multi-corpus Iranian Persian -> 12Hz codes (disk-lean) ==="
PYTHONPATH=. python -m qwen3_poc.prepare_multicorpus \
  --out-dir "${DATA_DIR}" \
  --download-dir "${WORK_DIR}/raw_tmp" \
  --mana-max-files 20 \
  --neyshekar-max-files 16 \
  --neyshekar-min-hnr 0.45 \
  --max-rms-range-db 12.0 \
  --max-f0-ratio 2.6 \
  --download-workers 16 \
  --encode-batch-size 32

echo "=== [4/6] Stage 1: ${S1_STEPS} steps Full Talker SFT (lr=1.2e-5, code_predictor FROZEN, balanced 45/30/25 mix) ==="
PYTHONPATH=. python -m qwen3_poc.train_qwen3_fa \
  --qwen3-repo-dir "${QWEN_REPO}" \
  --base-model "${INIT_DIR}/best" \
  --assets-model "${INIT_DIR}/best" \
  --train-jsonl "${DATA_DIR}/train_codes.jsonl" \
  --val-jsonl "${DATA_DIR}/val_codes.jsonl" \
  --out-dir "${S1_DIR}" \
  --source-weights "podcast_studio=0.45,neyshekar=0.30,mana=0.25" \
  --max-steps "${S1_STEPS}" \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 1.2e-5 \
  --min-lr 1.0e-6 \
  --warmup-steps 200 \
  --eval-every 500 \
  --save-every 6500 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir stage1_best

echo "=== [5/6] Stage 2: ${S2_STEPS} steps gentle studio polish (lr=1.5e-6, code_predictor UNFROZEN on pure studio ONLY) ==="
PYTHONPATH=. python -m qwen3_poc.train_qwen3_fa \
  --qwen3-repo-dir "${QWEN_REPO}" \
  --base-model "${S1_DIR}/best" \
  --assets-model "${INIT_DIR}/best" \
  --train-jsonl "${DATA_DIR}/studio_polish_codes.jsonl" \
  --val-jsonl "${DATA_DIR}/val_codes.jsonl" \
  --out-dir "${S2_DIR}" \
  --source-weights "podcast_studio=0.65,mana=0.35" \
  --max-steps "${S2_STEPS}" \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 1.5e-6 \
  --min-lr 3.0e-7 \
  --warmup-steps 80 \
  --eval-every 200 \
  --save-every 800 \
  --unfreeze-code-predictor \
  --sub-talker-weight 0.25 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir stage2_polish

echo "=== [6/6] Evaluating BOTH stage1_best & stage2_polish on Raw Persian (numbers expanded, ZERO G2P) ==="
PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
  --model-path "${S1_DIR}/best" \
  --refs-json "${DATA_DIR}/eval_refs.json" \
  --out-dir "${EVAL_DIR}/stage1_best" \
  --language Persian \
  --max-refs 2 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir eval_stage1_best

PYTHONPATH=. python -m qwen3_poc.eval_qwen3_fa \
  --model-path "${S2_DIR}/best" \
  --refs-json "${DATA_DIR}/eval_refs.json" \
  --out-dir "${EVAL_DIR}/stage2_polish" \
  --language Persian \
  --max-refs 2 \
  --push-to-hub "${HUB_REPO}" \
  --hub-subdir eval_stage2_polish

echo "=== EXP1 ALL DONE! Both checkpoints & eval WAVs uploaded to private ${HUB_REPO}. ==="
