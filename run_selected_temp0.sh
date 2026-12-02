#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-text-eval/bin/activate

BASE_URL="${BASE_URL:-http://127.0.0.1:8002/v1}"
MODEL="${MODEL:-Qwen/Qwen3-VL-4B-Instruct}"
RUN_NAME="${1:-4b-base-temp0}"

# Per-run scratch files: fixed /tmp/vllm_*.json paths can be owned by another
# user on this shared host.
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "========================================"
echo "Run name    : $RUN_NAME"
echo "Model       : $MODEL"
echo "Base URL    : $BASE_URL"
echo "Temperature : 0"
echo "========================================"


# ------------------------------------------------------------
# 1. Wait until vLLM server is ready
# ------------------------------------------------------------
echo "[1/4] Waiting for vLLM server..."

MAX_WAIT=600
WAITED=0

until curl -sf "${BASE_URL}/models" >"$TMP_DIR/vllm_models.json"; do
    if [ "$WAITED" -ge "$MAX_WAIT" ]; then
        echo "[ERROR] vLLM server did not become ready within ${MAX_WAIT}s."
        exit 1
    fi

    sleep 5
    WAITED=$((WAITED + 5))
done

echo "[OK] vLLM server is ready."


# ------------------------------------------------------------
# 2. Check that requested model is actually served
# ------------------------------------------------------------
python - "$MODEL" "$TMP_DIR/vllm_models.json" <<'PY'
import json
import sys

model = sys.argv[1]

with open(sys.argv[2]) as f:
    data = json.load(f)

available = [x["id"] for x in data.get("data", [])]

print("Available models:")
for x in available:
    print(" -", x)

if model not in available:
    raise SystemExit(
        f"\n[ERROR] Requested model {model!r} is not served by vLLM."
    )

print(f"[OK] Model found: {model}")
PY


# ------------------------------------------------------------
# 3. Send a real temperature=0 request to vLLM
# ------------------------------------------------------------
echo "[2/4] Checking whether vLLM accepts temperature=0..."

HTTP_CODE=$(curl -sS \
    -o "$TMP_DIR/vllm_temp0_probe.json" \
    -w "%{http_code}" \
    "${BASE_URL}/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${MODEL}\",
        \"messages\": [
            {
                \"role\": \"user\",
                \"content\": \"Reply with OK.\"
            }
        ],
        \"temperature\": 0,
        \"max_tokens\": 1
    }")

if [ "$HTTP_CODE" != "200" ]; then
    echo "[ERROR] vLLM rejected temperature=0 request."
    echo "HTTP status: $HTTP_CODE"
    cat "$TMP_DIR/vllm_temp0_probe.json"
    exit 1
fi

echo "[OK] vLLM accepted an actual temperature=0 request."


# ------------------------------------------------------------
# Helper: verify recorded temperature after benchmark
# ------------------------------------------------------------
verify_temperature() {
    SUMMARY="$1"

    python - "$SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])

if not path.exists():
    raise SystemExit(f"[ERROR] summary.json not found: {path}")

data = json.loads(path.read_text())

temperature = data.get("generation", {}).get("temperature")

print(f"[CHECK] {path}")
print(f"        recorded temperature = {temperature}")

if temperature != 0 and temperature != 0.0:
    raise SystemExit(
        f"[ERROR] Expected temperature=0, got {temperature!r}"
    )

print("[OK] temperature=0 confirmed.")
PY
}


# ------------------------------------------------------------
# 4. Run selected benchmarks
# ------------------------------------------------------------
echo "[3/4] Running IFEval..."

python easy/ifeval/run.py \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --temperature 0 \
    --run-name "$RUN_NAME"

verify_temperature \
    "easy/ifeval/results/${RUN_NAME}/summary.json"


echo "[3/4] Running MMLU-Pro..."

python hard/mmlu-pro/run.py \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --temperature 0 \
    --run-name "$RUN_NAME"

verify_temperature \
    "hard/mmlu-pro/results/${RUN_NAME}/summary.json"


echo "[3/4] Running AIME-25..."

python extreme/aime-25/run.py \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --temperature 0 \
    --concurrency 2 \
    --run-name "$RUN_NAME"

verify_temperature \
    "extreme/aime-25/results/${RUN_NAME}/summary.json"

echo "[3/4] Running MMMU-Pro (VLM)..."

python VLM-benchmark/mmmu-pro/run.py \
    --base-url "$BASE_URL" \
    --model "$MODEL" \
    --temperature 0 \
    --run-name "$RUN_NAME"

verify_temperature \
    "VLM-benchmark/mmmu-pro/results/${RUN_NAME}/summary.json"

echo "[4/4] All benchmarks completed successfully."
echo
echo "Results:"
echo "  easy/ifeval/results/${RUN_NAME}/"
echo "  hard/mmlu-pro/results/${RUN_NAME}/"
echo "  extreme/aime-25/results/${RUN_NAME}/"
echo "  VLM-benchmark/mmmu-pro/results/${RUN_NAME}/"
