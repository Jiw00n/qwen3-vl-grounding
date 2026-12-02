#!/usr/bin/env bash
set -euo pipefail

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
PROJECT="${ROOT}"
SFT_ROOT="${ROOT}/qwen3-vl-src/qwen-vl-finetune"
OUTPUT_DIR="${SFT_ROOT}/output/groundcua-qwen3-vl-8b-sft-zero2"
SNAPSHOT_DIR="${OUTPUT_DIR}/eval_snapshots"
if [[ -n "${GROUND_CUA_VAL_PARQUET:-}" ]]; then
  VAL_PARQUET="${GROUND_CUA_VAL_PARQUET}"
elif [[ -f "${ROOT}/datasets/groundcua/easyr1/val.parquet" ]]; then
  VAL_PARQUET="${ROOT}/datasets/groundcua/easyr1/val.parquet"
elif [[ -f "${ROOT}/datasets/groundcua/easyr1/validation.parquet" ]]; then
  VAL_PARQUET="${ROOT}/datasets/groundcua/easyr1/validation.parquet"
else
  VAL_PARQUET="${ROOT}/datasets/groundcua/easyr1/val.parquet"
fi
PORT=${PORT:-8002}
BASE_URL="http://127.0.0.1:${PORT}/v1"
MODEL_ALIAS="Qwen/Qwen3-VL-8B-Instruct"
GPU_IDS=${GPU_IDS:-0,1,2,3}
GROUND_CUA_CONCURRENCY=${GROUND_CUA_CONCURRENCY:-32}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.80}

cd "${PROJECT}"
mkdir -p .runtime/vllm-logs

notify_email() {
  local rc=${1:-0}
  [[ -z "${NOTIFY_EMAIL:-}" ]] && return 0
  command -v mail >/dev/null 2>&1 || return 0
  local status
  if [[ "${rc}" -eq 0 ]]; then
    status="COMPLETED"
  else
    status="FAILED (exit=${rc})"
  fi
  {
    echo "GroundCUA post-SFT evaluation pipeline finished."
    echo
    echo "Host: $(hostname)"
    echo "Status: ${status}"
    echo "Finished: $(date --iso-8601=seconds)"
    echo
    echo "GroundCUA results: ${PROJECT}/results/groundcua/"
    echo
    echo "Benchmark runs:"
    find easy/ifeval/results -maxdepth 1 -type d -name 'GroundCUA-step*-8B' -printf '  %f\n' 2>/dev/null | sort -V || true
  } | mail -s "[GroundCUA] Post-SFT evaluation ${status} - $(hostname)" "${NOTIFY_EMAIL}" || true
}

on_exit() {
  local rc=$?
  trap - EXIT INT TERM
  notify_email "${rc}"
  exit "${rc}"
}
trap on_exit EXIT INT TERM

is_sft_running() {
  pgrep -af "qwenvl/train/train_qwen.py" | grep -F -- "--output_dir ${OUTPUT_DIR}" >/dev/null 2>&1
}

echo "============================================================"
echo "GroundCUA post-SFT watcher"
echo "SFT output : ${OUTPUT_DIR}"
echo "Snapshots  : ${SNAPSHOT_DIR}"
echo "Val parquet: ${VAL_PARQUET}"
echo "============================================================"

echo "[1] Waiting for the current GroundCUA SFT to finish..."
while is_sft_running; do
  sleep 60
done

echo "[2] SFT process is no longer running."

if [[ ! -f "${VAL_PARQUET}" ]]; then
  echo "ERROR: GroundCUA validation parquet not found: ${VAL_PARQUET}"
  exit 1
fi

mapfile -t SNAPSHOTS < <(
  find "${SNAPSHOT_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'epoch-*-step-*' -printf '%f\n' 2>/dev/null |
    sort -t- -k4,4n
)

if [[ "${#SNAPSHOTS[@]}" -ne 4 ]]; then
  echo "ERROR: expected exactly 4 evaluation snapshots, found ${#SNAPSHOTS[@]}"
  printf '  %s\n' "${SNAPSHOTS[@]:-}"
  exit 1
fi

echo "Found snapshots:"
printf '  %s\n' "${SNAPSHOTS[@]}"

source ~/miniconda3/etc/profile.d/conda.sh

is_groundcua_complete() {
  local run_name=$1
  python3 - "${run_name}" <<'PY'
import json, sys
from pathlib import Path
p = Path("results/groundcua") / sys.argv[1] / "summary.json"
if not p.exists():
    raise SystemExit(1)
try:
    x = json.loads(p.read_text())
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if x.get("status") == "complete" else 1)
PY
}

is_general_complete() {
  local run_name=$1
  python3 - "${run_name}" <<'PY'
import json, sys
from pathlib import Path
run = sys.argv[1]
paths = [
    Path("easy/ifeval/results") / run / "summary.json",
    Path("hard/mmlu-pro/results") / run / "summary.json",
    Path("extreme/aime-25/results") / run / "summary.json",
    Path("VLM-benchmark/mmmu-pro/results") / run / "summary.json",
]
for p in paths:
    if not p.exists():
        raise SystemExit(1)
    try:
        x = json.loads(p.read_text())
    except Exception:
        raise SystemExit(1)
    if x.get("status") != "complete":
        raise SystemExit(1)
raise SystemExit(0)
PY
}

wait_vllm() {
  for _ in $(seq 1 120); do
    if curl -sf "${BASE_URL}/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 10
  done
  return 1
}

SERVER_PID=""

start_server() {
  local snapshot=$1
  local run_name=$2
  local log=".runtime/vllm-logs/${run_name}.log"

  echo "Starting vLLM for ${run_name}..."
  conda activate ~/miniconda3/envs/vllm

  CUDA_VISIBLE_DEVICES="${GPU_IDS}" setsid vllm serve "${snapshot}" \
    --served-model-name "${MODEL_ALIAS}" \
    --tensor-parallel-size 4 \
    --dtype bfloat16 \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --max-model-len 262144 \
    --port "${PORT}" \
    > "${log}" 2>&1 &
  SERVER_PID=$!

  if ! wait_vllm; then
    echo "ERROR: vLLM did not become ready for ${run_name}"
    tail -100 "${log}" || true
    stop_server
    exit 1
  fi
}

stop_server() {
  if [[ -z "${SERVER_PID:-}" ]]; then
    return 0
  fi

  kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      break
    fi
    sleep 2
  done

  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -KILL -- "-${SERVER_PID}" 2>/dev/null || true
  fi

  SERVER_PID=""
  sleep 10
}

echo
echo "============================================================"
echo "PHASE A: GroundCUA validation for all four SFT checkpoints"
echo "============================================================"

for snapshot_name in "${SNAPSHOTS[@]}"; do
  snapshot="${SNAPSHOT_DIR}/${snapshot_name}"
  step=$(sed -n 's/.*-step-\([0-9][0-9]*\)$/\1/p' <<< "${snapshot_name}")
  [[ -n "${step}" ]] || { echo "ERROR: failed to parse step from ${snapshot_name}"; exit 1; }
  run_name="GroundCUA-step${step}-8B"

  echo
  echo "Checkpoint: ${snapshot}"
  echo "Run name  : ${run_name}"

  if is_groundcua_complete "${run_name}"; then
    echo "[SKIP] GroundCUA validation already complete."
    continue
  fi

  start_server "${snapshot}" "${run_name}"
  conda deactivate || true
  source "${ROOT}/.venv-qwen-sft/bin/activate"

  python scripts/eval_groundcua_val.py \
    --parquet "${VAL_PARQUET}" \
    --base-url "${BASE_URL}" \
    --model "${MODEL_ALIAS}" \
    --temperature 0 \
    --concurrency "${GROUND_CUA_CONCURRENCY}" \
    --run-name "${run_name}"

  deactivate || true
  stop_server
done

echo
echo "============================================================"
echo "PHASE A complete."
echo "PHASE B: General benchmarks for all four SFT checkpoints"
echo "============================================================"

for snapshot_name in "${SNAPSHOTS[@]}"; do
  snapshot="${SNAPSHOT_DIR}/${snapshot_name}"
  step=$(sed -n 's/.*-step-\([0-9][0-9]*\)$/\1/p' <<< "${snapshot_name}")
  [[ -n "${step}" ]] || { echo "ERROR: failed to parse step from ${snapshot_name}"; exit 1; }
  run_name="GroundCUA-step${step}-8B"

  echo
  echo "Checkpoint: ${snapshot}"
  echo "Run name  : ${run_name}"

  if is_general_complete "${run_name}"; then
    echo "[SKIP] General benchmarks already complete."
    continue
  fi

  start_server "${snapshot}" "${run_name}"
  conda deactivate || true

  BASE_URL="${BASE_URL}" MODEL="${MODEL_ALIAS}" \
    bash run_selected_temp0.sh "${run_name}"

  stop_server
done

echo
echo "============================================================"
echo "All four GroundCUA checkpoints evaluated."
echo "============================================================"

RUNS=()
for snapshot_name in "${SNAPSHOTS[@]}"; do
  step=$(sed -n 's/.*-step-\([0-9][0-9]*\)$/\1/p' <<< "${snapshot_name}")
  RUNS+=("GroundCUA-step${step}-8B")
done

python scripts/show_benchmark_table.py "${RUNS[@]}" --details || true

echo
echo "GroundCUA validation summaries:"
for f in results/groundcua/GroundCUA-step*-8B/summary.json; do
  [[ -f "${f}" ]] || continue
  python3 - "${f}" <<'PY'
import json, sys
x = json.load(open(sys.argv[1]))
print(f"{x['run_name']}: accuracy={x['metrics']['accuracy']:.2f}, "
      f"format={x['metrics']['format_rate']:.2f}, "
      f"n={x['num_samples']}")
PY
done
