#!/usr/bin/env bash
set -euo pipefail

# 4B counterpart of sft_qwen3_8b_groundcua_smoke.sh. Same knobs and defaults;
# only the model and output paths differ. Run it with
#   DEEPSPEED_CONFIG=./scripts/zero2.json OPTIM=adamw_torch_fused
# to exercise the exact recipe the full run uses.

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
MODEL_PATH=${MODEL_PATH:-${ROOT}/Qwen3-VL-4B-Instruct}
SFT_ROOT=${ROOT}/qwen3-vl-src/qwen-vl-finetune
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
GPU_IDS=${GPU_IDS:-0,1,2,3}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}

# Tunable smoke/throughput-test knobs.
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS:-4}
MAX_STEPS=${MAX_STEPS:-100}
MAX_PIXELS=${MAX_PIXELS:-2359296}
MIN_PIXELS=${MIN_PIXELS:-262144}
SAVE_STRATEGY=${SAVE_STRATEGY:-steps}
SAVE_STEPS=${SAVE_STEPS:-${MAX_STEPS}}
OUTPUT_DIR=${OUTPUT_DIR:-${SFT_ROOT}/output/groundcua-qwen3-vl-4b-sft-smoke-bs${PER_DEVICE_BATCH_SIZE}-ga${GRAD_ACCUM_STEPS}}

DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-./scripts/zero3.json}
OPTIM=${OPTIM:-adamw_torch}
GRADIENT_CHECKPOINTING=${GRADIENT_CHECKPOINTING:-True}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-8}
DATALOADER_PERSISTENT_WORKERS=${DATALOADER_PERSISTENT_WORKERS:-False}
DATALOADER_PREFETCH_FACTOR=${DATALOADER_PREFETCH_FACTOR:-2}
DATALOADER_PIN_MEMORY=${DATALOADER_PIN_MEMORY:-True}
DECODE_UNUSED_TEXT=${DECODE_UNUSED_TEXT:-False}
SKIP_FINAL_SAVE=${SKIP_FINAL_SAVE:-False}
SAVE_EVAL_SNAPSHOTS=${SAVE_EVAL_SNAPSHOTS:-False}
# Keep raw NaN losses visible; the Trainer otherwise replaces them and they
# show up as 0.0, which silently hid a diverged run.
LOGGING_NAN_INF_FILTER=${LOGGING_NAN_INF_FILTER:-True}
EVAL_SNAPSHOT_DIR=${EVAL_SNAPSHOT_DIR:-${OUTPUT_DIR}/eval_snapshots}

cd "${SFT_ROOT}"

# Smoke data: generated separately with tools/prepare_groundcua_sft.py --limit 1000.
export GROUND_CUA_SFT_SMOKE_JSONL=${GROUND_CUA_SFT_SMOKE_JSONL:-${ROOT}/datasets/groundcua/sft/qwen3vl_train_smoke.jsonl}

GLOBAL_BATCH=$((NPROC_PER_NODE * PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS))
echo "GroundCUA 4B SFT smoke/throughput test"
echo "  GPUs:                    ${NPROC_PER_NODE} (${GPU_IDS})"
echo "  model:                   ${MODEL_PATH}"
echo "  per-device batch:        ${PER_DEVICE_BATCH_SIZE}"
echo "  grad accumulation:       ${GRAD_ACCUM_STEPS}"
echo "  effective global batch:  ${GLOBAL_BATCH}"
echo "  max steps:               ${MAX_STEPS}"
echo "  DeepSpeed config:        ${DEEPSPEED_CONFIG}"
echo "  optimizer:               ${OPTIM}"
echo "  gradient checkpointing:  ${GRADIENT_CHECKPOINTING}"
echo "  dataloader workers:      ${DATALOADER_NUM_WORKERS}"
echo "  persistent workers:      ${DATALOADER_PERSISTENT_WORKERS}"
echo "  prefetch factor:         ${DATALOADER_PREFETCH_FACTOR}"
echo "  pin memory:              ${DATALOADER_PIN_MEMORY}"
echo "  decode unused text:      ${DECODE_UNUSED_TEXT}"
echo "  skip final save:         ${SKIP_FINAL_SAVE}"
echo "  save eval snapshots:     ${SAVE_EVAL_SNAPSHOTS}"
echo "  output:                  ${OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES=${GPU_IDS} \
torchrun \
  --nproc_per_node=${NPROC_PER_NODE} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  qwenvl/train/train_qwen.py \
  --deepspeed "${DEEPSPEED_CONFIG}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_use groundcua_sft_smoke \
  --data_flatten True \
  --data_packing False \
  --decode_unused_text ${DECODE_UNUSED_TEXT} \
  --tune_mm_vision True \
  --tune_mm_mlp True \
  --tune_mm_llm True \
  --bf16 True \
  --output_dir "${OUTPUT_DIR}" \
  --max_steps ${MAX_STEPS} \
  --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
  --gradient_accumulation_steps ${GRAD_ACCUM_STEPS} \
  --max_pixels ${MAX_PIXELS} \
  --min_pixels ${MIN_PIXELS} \
  --save_strategy ${SAVE_STRATEGY} \
  --save_steps ${SAVE_STEPS} \
  --save_total_limit 1 \
  --save_eval_snapshots ${SAVE_EVAL_SNAPSHOTS} \
  --eval_snapshot_dir "${EVAL_SNAPSHOT_DIR}" \
  --learning_rate 3e-6 \
  --weight_decay 0 \
  --warmup_ratio 0.05 \
  --max_grad_norm 1.0 \
  --lr_scheduler_type cosine \
  --optim ${OPTIM} \
  --logging_steps 1 \
  --logging_nan_inf_filter ${LOGGING_NAN_INF_FILTER} \
  --model_max_length 8192 \
  --gradient_checkpointing ${GRADIENT_CHECKPOINTING} \
  --dataloader_num_workers ${DATALOADER_NUM_WORKERS} \
  --dataloader_persistent_workers ${DATALOADER_PERSISTENT_WORKERS} \
  --dataloader_prefetch_factor ${DATALOADER_PREFETCH_FACTOR} \
  --dataloader_pin_memory ${DATALOADER_PIN_MEMORY} \
  --skip_final_save ${SKIP_FINAL_SAVE} \
  --report_to none
