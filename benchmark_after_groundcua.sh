#!/usr/bin/env bash
set -euo pipefail

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
EASYR1="$ROOT/easyr1"

EXP_DIR="$EASYR1/checkpoints/qwen3_vl_gui_specialization/qwen3_vl_8b_groundcua_grpo"
TRACKER="$EXP_DIR/checkpoint_tracker.json"

PORT=8002
MODEL_ALIAS="Qwen/Qwen3-VL-8B-Instruct"

echo "[1] Waiting for GroundCUA training to finish..."

while pgrep -f "verl.trainer.main.*qwen3_vl_8b_groundcua_grpo" >/dev/null; do
    sleep 60
done

echo "[2] Training process finished."

if [[ ! -f "$TRACKER" ]]; then
    echo "ERROR: checkpoint tracker not found:"
    echo "$TRACKER"
    exit 1
fi

BEST_STEP=$(python3 - <<PY
import json
with open("$TRACKER") as f:
    x = json.load(f)
print(x["best_global_step"])
PY
)

BEST_CKPT="$EXP_DIR/global_step_${BEST_STEP}/actor/huggingface"

echo "Best step: $BEST_STEP"
echo "Best checkpoint: $BEST_CKPT"

if [[ ! -d "$BEST_CKPT" ]]; then
    echo "ERROR: best checkpoint directory does not exist."
    exit 1
fi

echo "[3] Starting vLLM..."

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/miniconda3/envs/vllm

mkdir -p "$ROOT/.runtime/vllm-logs"

setsid vllm serve "$BEST_CKPT" \
    --served-model-name "$MODEL_ALIAS" \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.80 \
    --max-model-len 262144 \
    --port "$PORT" \
    > "$ROOT/.runtime/vllm-logs/groundcua-best.log" 2>&1 &

VLLM_PID=$!

cleanup() {
    echo "Stopping vLLM..."
    kill "$VLLM_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "[4] Waiting for vLLM..."

for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null; then
        echo "vLLM ready."
        break
    fi

    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "ERROR: vLLM terminated."
        tail -100 "$ROOT/.runtime/vllm-logs/groundcua-best.log"
        exit 1
    fi

    sleep 10
done

curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null || {
    echo "ERROR: vLLM did not become ready."
    exit 1
}

RUN_NAME="groundcua-best-step${BEST_STEP}-temp0"

echo "[5] Running benchmarks: $RUN_NAME"

cd "$ROOT"

bash run_selected_temp0.sh "$RUN_NAME"

echo
echo "========================================"
echo " GroundCUA benchmark completed"
echo " Best step: $BEST_STEP"
echo " Run name : $RUN_NAME"
echo "========================================"

./show_benchmark_table.sh
