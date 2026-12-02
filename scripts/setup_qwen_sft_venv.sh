#!/usr/bin/env bash
# Build .venv-qwen-sft matching the 8B GroundCUA SFT environment exactly.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}
UV=${UV:-uv}

echo "=== creating .venv-qwen-sft (python3.10) ==="
"${UV}" venv --seed --python "${QWEN_SFT_PYTHON:-3.10}" .venv-qwen-sft

echo "=== installing pinned packages (torch cu124 index) ==="
VIRTUAL_ENV="${ROOT}/.venv-qwen-sft" "${UV}" pip install \
  -r scripts/requirements-qwen-sft.txt \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match

echo
echo "=== verification ==="
./.venv-qwen-sft/bin/python - <<'PY'
import torch, transformers, deepspeed, accelerate
print("torch      :", torch.__version__, "| cuda:", torch.version.cuda,
      "| available:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
print("transformers:", transformers.__version__)
print("deepspeed  :", deepspeed.__version__)
print("accelerate :", accelerate.__version__)
import flash_attn
print("flash_attn :", flash_attn.__version__)
from flash_attn import flash_attn_func
print("flash_attn_func import: OK")
import pyarrow, PIL
print("pyarrow    :", pyarrow.__version__, "| pillow:", PIL.__version__)
try:
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    print("Qwen3VL classes: OK")
except Exception as e:
    print("Qwen3VL classes: FAIL", e)
PY
echo "=== venv size ==="; du -sh .venv-qwen-sft
