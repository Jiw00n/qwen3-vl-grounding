#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="$ROOT/easyr1/checkpoints/qwen3_vl_gui_specialization/qwen3_vl_4b_screenspot_v2_grpo/global_step_213/actor/huggingface"
PORT="${PORT:-8002}"
GPUS="${GPUS:-0}"
TP_SIZE="${TP_SIZE:-1}"
# DP_SIZE replicas x TP_SIZE GPUs each; replicas share one endpoint.
DP_SIZE="${DP_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"

source "$ROOT/.venv-vllm/bin/activate"

echo "========================================"
echo "Serving ScreenSpot-V2 GRPO STEP 213"
echo "Model: $MODEL_PATH"
echo "Port : $PORT"
echo "GPU  : $GPUS (TP=$TP_SIZE, DP=$DP_SIZE)"
echo "========================================"

if [ ! -d "$MODEL_PATH" ]; then
  echo "[ERROR] Checkpoint not found:"
  echo "$MODEL_PATH"
  exit 1
fi

CUDA_VISIBLE_DEVICES="$GPUS" vllm serve \
  "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --served-model-name \
    Qwen/Qwen3-VL-4B-Instruct \
    Qwen3-VL-4B-GRPO-step213 \
  --tensor-parallel-size "$TP_SIZE" \
  --data-parallel-size "$DP_SIZE" \
  --dtype bfloat16 \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len 262144 \
  --generation-config auto \
  --override-generation-config '{"temperature":1.0,"top_p":1.0,"top_k":40,"repetition_penalty":1.0,"max_new_tokens":32768}'
