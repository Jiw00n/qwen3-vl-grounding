#!/usr/bin/env bash
# Root-cause diagnostic for the 4B GroundCUA NaN divergence.
#
# Runs a handful of optimizer steps with the production recipe but with
# --logging_nan_inf_filter False so raw NaN losses are visible instead of
# being silently replaced by the Trainer.
#
# Knobs for isolating the cause (defaults reproduce the failing run):
#   TUNE_VISION / TUNE_MLP / TUNE_LLM   which module groups are trainable
#   MODEL_PATH                          swap in an untied-embedding copy
#   DEEPSPEED_CONFIG                    zero2.json (default) or zero3.json
#   TAG                                 output/log suffix
set -uo pipefail

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
SFT_ROOT="${ROOT}/qwen3-vl-src/qwen-vl-finetune"
MODEL_PATH=${MODEL_PATH:-${ROOT}/Qwen3-VL-4B-Instruct}
TAG=${TAG:-A-baseline}
OUTPUT_DIR="${SFT_ROOT}/output/diag-4b-${TAG}"
LOG="${ROOT}/.runtime/logs/diag-4b-${TAG}.log"

NPROC_PER_NODE=${NPROC_PER_NODE:-4}
GPU_IDS=${GPU_IDS:-0,1,2,3}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
MAX_STEPS=${MAX_STEPS:-5}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-./scripts/zero2.json}
TUNE_VISION=${TUNE_VISION:-True}
TUNE_MLP=${TUNE_MLP:-True}
TUNE_LLM=${TUNE_LLM:-True}
LEARNING_RATE=${LEARNING_RATE:-3e-6}

cd "${SFT_ROOT}"
export GROUND_CUA_SFT_SMOKE_JSONL=${GROUND_CUA_SFT_SMOKE_JSONL:-${ROOT}/datasets/groundcua/sft/qwen3vl_train_smoke.jsonl}
rm -rf "${OUTPUT_DIR}"

echo "============================================================"
echo "DIAG ${TAG}"
echo "  model      : ${MODEL_PATH}"
echo "  deepspeed  : ${DEEPSPEED_CONFIG}"
echo "  tune       : vision=${TUNE_VISION} mlp=${TUNE_MLP} llm=${TUNE_LLM}"
echo "  steps      : ${MAX_STEPS} (grad accum ${GRAD_ACCUM_STEPS}, lr ${LEARNING_RATE})"
echo "  log        : ${LOG}"
echo "============================================================"

CUDA_VISIBLE_DEVICES=${GPU_IDS} \
"${ROOT}/.venv-qwen-sft/bin/torchrun" \
  --nproc_per_node=${NPROC_PER_NODE} \
  --master_addr=127.0.0.1 \
  --master_port=${MASTER_PORT} \
  qwenvl/train/train_qwen.py \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_use groundcua_sft_smoke \
  --data_flatten True \
  --data_packing False \
  --decode_unused_text False \
  --tune_mm_vision ${TUNE_VISION} \
  --tune_mm_mlp ${TUNE_MLP} \
  --tune_mm_llm ${TUNE_LLM} \
  --bf16 True \
  --output_dir "${OUTPUT_DIR}" \
  --max_steps ${MAX_STEPS} \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
  --max_pixels 2359296 \
  --min_pixels 262144 \
  --save_strategy no \
  --learning_rate ${LEARNING_RATE} \
  --weight_decay 0 \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --lr_scheduler_type cosine \
  --optim adamw_torch_fused \
  --logging_steps 1 \
  --logging_nan_inf_filter False \
  --model_max_length 8192 \
  --gradient_checkpointing True \
  --dataloader_num_workers 4 \
  --dataloader_persistent_workers False \
  --dataloader_prefetch_factor 2 \
  --dataloader_pin_memory True \
  --skip_final_save True \
  --report_to none \
  2>&1 | tee "${LOG}"

echo
echo "=== raw loss / grad_norm ==="
tr '\r' '\n' < "${LOG}" | grep -aoE "\{'loss'[^}]*\}" | head -20
rm -rf "${OUTPUT_DIR}"
