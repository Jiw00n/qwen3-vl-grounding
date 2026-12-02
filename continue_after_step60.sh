#!/bin/bash
set -euo pipefail

cd /home/kwangryeol/workspace/Qwen3-8B-Instruct

BASE_URL="http://127.0.0.1:8002/v1"
RUN60="screenspot-v2-step60-temp0"
RUN213="screenspot-v2-step213-temp0"

mkdir -p .runtime/vllm-logs


# ============================================================
# Check whether all benchmarks for a run are complete
# ============================================================
is_run_complete() {
    local run_name="$1"

    python - "$run_name" <<'PY'
import json
import sys
from pathlib import Path

run = sys.argv[1]

paths = [
    Path("easy/ifeval/results") / run / "summary.json",
    Path("hard/mmlu-pro/results") / run / "summary.json",
    Path("extreme/aime-25/results") / run / "summary.json",
    Path("VLM-benchmark/mmmu-pro/results") / run / "summary.json",
]

for path in paths:
    if not path.exists():
        raise SystemExit(1)

    try:
        data = json.loads(path.read_text())
    except Exception:
        raise SystemExit(1)

    if data.get("status") != "complete":
        raise SystemExit(1)

raise SystemExit(0)
PY
}


# ============================================================
# 1. Wait for currently-running step60 benchmark
# ============================================================
echo "============================================================"
echo "Waiting for step60 benchmark to complete..."
echo "Run: $RUN60"
echo "============================================================"

while ! is_run_complete "$RUN60"; do
    sleep 30
done

echo "[OK] step60 benchmarks are complete."


# ============================================================
# 2. Stop current step60 vLLM
# ============================================================
echo
echo "Stopping step60 vLLM..."

mapfile -t PIDS < <(
    pgrep -f "vllm serve .*global_step_60/actor/huggingface" || true
)

if [ "${#PIDS[@]}" -eq 0 ]; then
    echo "[ERROR] Could not find step60 vLLM process."
    echo
    echo "Current vLLM processes:"
    pgrep -af "vllm" || true
    exit 1
fi

echo "Found step60 vLLM PID(s): ${PIDS[*]}"

for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
done

# Wait for port 8002 to go down
for _ in $(seq 1 60); do
    if ! curl -sf "${BASE_URL}/models" >/dev/null 2>&1; then
        break
    fi
    sleep 2
done

if curl -sf "${BASE_URL}/models" >/dev/null 2>&1; then
    echo "[ERROR] Port 8002 is still serving after stopping step60."
    exit 1
fi

echo "[OK] step60 vLLM stopped."


# ============================================================
# 3. Start step213 vLLM in its own process group
# ============================================================
echo
echo "Starting step213 vLLM..."

setsid bash vLLM-scripts/serve_screenspot_v2_step213.sh \
    > .runtime/vllm-logs/step213.log 2>&1 &

SERVER_PID=$!

echo "$SERVER_PID" > .runtime/vllm-logs/step213.pid

echo "[OK] step213 vLLM launched."
echo "PID : $SERVER_PID"
echo "Log : .runtime/vllm-logs/step213.log"


# ============================================================
# Cleanup step213 server when benchmark finishes
# ============================================================
cleanup() {
    echo
    echo "Stopping step213 vLLM..."

    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true

    for _ in $(seq 1 30); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            break
        fi
        sleep 2
    done

    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Server did not stop gracefully; sending SIGKILL."
        kill -KILL -- "-${SERVER_PID}" 2>/dev/null || true
    fi
}

trap cleanup EXIT INT TERM


# ============================================================
# 4. Run step213 benchmarks
#
# run_selected_temp0.sh already waits for /v1/models,
# so we do not need another server-ready loop here.
# ============================================================
echo
echo "============================================================"
echo "Running step213 benchmarks"
echo "============================================================"

bash run_selected_temp0.sh "$RUN213"

echo
echo "============================================================"
echo "step213 benchmarks completed."
echo "============================================================"

bash show_benchmark_table.sh
