#!/usr/bin/env bash
# Full GroundCUA 4B pipeline, mirroring the coworker's 8B run.
#
#   PHASE 0  wait until GPUs 0-3 stay idle for 30 consecutive minutes
#   PHASE 1  guard: prepared data must exist and match the expected counts
#   PHASE 2  full-parameter SFT (2 epochs, global batch 128)
#   PHASE 3  GroundCUA validation for each of the 4 milestone snapshots
#   PHASE 4  general benchmarks for each snapshot (vLLM up -> run -> down)
#   PHASE 5  summary
#
# Phases 3/4 skip any run whose summary.json is already complete, so the
# script can be re-run after an interruption.
set -uo pipefail

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export QWEN3_PROJECT_ROOT="${ROOT}"
cd "${ROOT}"

SFT_ROOT="${ROOT}/qwen3-vl-src/qwen-vl-finetune"
OUTPUT_DIR="${OUTPUT_DIR:-${SFT_ROOT}/output/groundcua-qwen3-vl-4b-sft-zero3}"
SNAPSHOT_DIR="${OUTPUT_DIR}/eval_snapshots"
VAL_PARQUET="${GROUND_CUA_VAL_PARQUET:-${ROOT}/datasets/groundcua/easyr1/validation.parquet}"
TRAIN_JSONL="${GROUND_CUA_SFT_JSONL:-${ROOT}/datasets/groundcua/sft/qwen3vl_train.jsonl}"
export GROUND_CUA_SFT_JSONL="${TRAIN_JSONL}"

GPU_IDS=${GPU_IDS:-0,1,2,3}
IDLE_MINUTES=${IDLE_MINUTES:-30}
IDLE_POLL_SECONDS=${IDLE_POLL_SECONDS:-60}
IDLE_MEM_MIB=${IDLE_MEM_MIB:-2000}
GROUND_CUA_CONCURRENCY=${GROUND_CUA_CONCURRENCY:-32}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.80}
VLLM_TP=${VLLM_TP:-4}
MODEL_ALIAS="Qwen/Qwen3-VL-4B-Instruct"
SKIP_GPU_WAIT=${SKIP_GPU_WAIT:-0}

LOG_ROOT="${ROOT}/.runtime/logs"
mkdir -p "${LOG_ROOT}" "${ROOT}/.runtime/vllm-logs"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

notify_email() {
  local rc=${1:-0} stage=${2:-pipeline}
  [[ -z "${NOTIFY_EMAIL:-}" ]] && return 0
  command -v mail >/dev/null 2>&1 || return 0
  local status; [[ ${rc} -eq 0 ]] && status="COMPLETED" || status="FAILED (exit=${rc})"
  {
    echo "GroundCUA 4B pipeline: ${stage} ${status}"
    echo "Host: $(hostname)"
    echo "Finished: $(date --iso-8601=seconds)"
    echo "Output: ${OUTPUT_DIR}"
  } | mail -s "[GroundCUA 4B] ${stage} ${status} - $(hostname)" "${NOTIFY_EMAIL}" || true
}

SERVER_PID=""
stop_server() {
  [[ -z "${SERVER_PID:-}" ]] && return 0
  log "stopping vLLM (pid ${SERVER_PID})"
  kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "${SERVER_PID}" 2>/dev/null || true
  for _ in $(seq 1 45); do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 2; done
  kill -0 "${SERVER_PID}" 2>/dev/null && { kill -KILL -- "-${SERVER_PID}" 2>/dev/null || kill -KILL "${SERVER_PID}" 2>/dev/null || true; }
  SERVER_PID=""
  sleep 15
}
on_exit() { local rc=$?; trap - EXIT INT TERM; stop_server; notify_email "${rc}" "pipeline"; exit "${rc}"; }
trap on_exit EXIT INT TERM

# ----------------------------------------------------------------- PHASE 0
gpus_idle() {
  local id mem
  for id in ${GPU_IDS//,/ }; do
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${id}" 2>/dev/null || echo 999999)
    [[ "${mem}" -gt "${IDLE_MEM_MIB}" ]] && return 1
    # any compute process at all (ours included) means the GPU is in use
    [[ -n "$(nvidia-smi -i "${id}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && return 1
  done
  return 0
}

# Track the GPU idle streak *while* waiting for the data pipeline, so a window
# that opens during data preparation still counts. Proceed only when the data
# is ready AND the GPUs have been idle for the required stretch.
wait_for_ready() {
  local need=$(( IDLE_MINUTES * 60 / IDLE_POLL_SECONDS )) streak=0 waited=0 data_ok=0
  log "PHASE 0: waiting for data + GPUs ${GPU_IDS} idle ${IDLE_MINUTES} min (poll ${IDLE_POLL_SECONDS}s)"
  while true; do
    if [[ -f "${TRAIN_JSONL}" && -f "${VAL_PARQUET}" ]]; then
      (( data_ok == 0 )) && log "  data ready"
      data_ok=1
    else
      data_ok=0
    fi

    if gpus_idle; then
      streak=$(( streak + 1 ))
    else
      (( streak > 0 )) && log "  GPUs busy again; idle streak reset (was ${streak})"
      streak=0
    fi

    if (( data_ok == 1 && streak >= need )); then
      log "PHASE 0: data ready and GPUs idle ${IDLE_MINUTES} min - proceeding"
      return 0
    fi

    if (( waited % 600 == 0 )); then
      log "  status: data=$( ((data_ok)) && echo ready || echo pending ) idle_streak=${streak}/${need} elapsed=$(( waited / 60 ))m"
    fi
    sleep "${IDLE_POLL_SECONDS}"; waited=$(( waited + IDLE_POLL_SECONDS ))
  done
}

# ----------------------------------------------------------------- PHASE 0b
# The data pipeline (download -> split -> JSONL) runs separately and takes
# hours. Wait for it rather than failing, so this script can be launched
# before the data is ready and still catch the GPU window.
wait_for_data() {
  local waited=0
  log "PHASE 0a: waiting for prepared GroundCUA data"
  while [[ ! -f "${TRAIN_JSONL}" || ! -f "${VAL_PARQUET}" ]]; do
    if (( waited % 600 == 0 )); then
      log "  waiting... train_jsonl=$([[ -f ${TRAIN_JSONL} ]] && echo yes || echo no) val_parquet=$([[ -f ${VAL_PARQUET} ]] && echo yes || echo no) (${waited}s)"
    fi
    sleep 60; waited=$(( waited + 60 ))
  done
  log "PHASE 0a: data files present"
}

print_config_table() {
  "${ROOT}/.venv-qwen-sft/bin/python" - "${TRAIN_JSONL}" "${VAL_PARQUET}" "${ROOT}/Qwen3-VL-4B-Instruct" <<'PY'
import sys, math, subprocess
import pyarrow.parquet as pq
jsonl, val, model = sys.argv[1:4]
n_train = sum(1 for _ in open(jsonl, "rb"))
n_val = pq.ParquetFile(val).metadata.num_rows
steps = math.ceil(math.ceil(n_train / 4) / 32) * 2
try:
    gpu = subprocess.run(["nvidia-smi","--query-gpu=name","--format=csv,noheader","-i","0"],
                         capture_output=True, text=True).stdout.strip()
except Exception:
    gpu = "?"
rows = [
    ("Model", "Qwen3-VL-4B-Instruct"), ("# GPUs", "4 (0,1,2,3)"), ("GPU type", gpu),
    ("Train samples", f"{n_train:,}"), ("Validation samples", f"{n_val:,}"),
    ("Epochs", "2"), ("Total optimizer steps", str(steps)),
    ("Checkpoint milestones", f"{steps//4}, {steps//2}, {3*steps//4}, {steps}"),
    ("Per-device batch", "1"), ("Gradient accumulation", "32"),
    ("Global batch", str(4*1*32)), ("LR", "3e-6"), ("Scheduler", "cosine"),
    ("Warmup ratio", "0.05"), ("Weight decay", "0"), ("Max grad norm", "1.0"),
    ("Optimizer", "adamw_torch_fused"), ("ZeRO stage", "2"), ("BF16", "True"),
    ("FlashAttention", "flash_attention_2"), ("Gradient checkpointing", "True"),
    ("Vision trainable", "True"), ("Merger trainable", "True"), ("LLM trainable", "True"),
    ("LoRA", "OFF"), ("min_pixels", "262144"), ("max_pixels", "2359296"),
    ("model_max_length", "8192"),
]
w = max(len(k) for k, _ in rows)
print("    " + "-" * (w + 34))
for k, v in rows:
    print(f"    {k:<{w}} | {v}")
print("    " + "-" * (w + 34))
expect = {"Train samples": "623,498", "Validation samples": "8,000",
          "Total optimizer steps": "9744", "Global batch": "128"}
bad = [k for k, v in rows if k in expect and v != expect[k]]
print("    MATCHES 8B RUN" if not bad else f"    *** MISMATCH: {bad} ***")
sys.exit(0 if not bad else 1)
PY
}

# ----------------------------------------------------------------- PHASE 1
check_data() {
  log "PHASE 1: verifying prepared data"
  [[ -f "${TRAIN_JSONL}" ]] || { log "ERROR: missing ${TRAIN_JSONL}"; return 1; }
  [[ -f "${VAL_PARQUET}" ]] || { log "ERROR: missing ${VAL_PARQUET}"; return 1; }
  "${ROOT}/.venv-qwen-sft/bin/python" - "${TRAIN_JSONL}" "${VAL_PARQUET}" <<'PY'
import sys, math
import pyarrow.parquet as pq
jsonl, val = sys.argv[1], sys.argv[2]
n_train = sum(1 for _ in open(jsonl, "rb"))
n_val = pq.ParquetFile(val).metadata.num_rows
steps = math.ceil(math.ceil(n_train / 4) / 32) * 2
print(f"    train JSONL rows : {n_train:,}")
print(f"    validation rows  : {n_val:,}")
print(f"    expected steps   : {steps} (milestones {steps//4}/{steps//2}/{3*steps//4}/{steps})")
ok = (n_train == 623498 and n_val == 8000 and steps == 9744)
print("    MATCHES 8B RUN" if ok else "    *** MISMATCH vs 8B run (623498/8000/9744) ***")
sys.exit(0 if ok else 1)
PY
}

# ----------------------------------------------------------------- PHASE 2
run_sft() {
  if [[ -d "${SNAPSHOT_DIR}" ]] && [[ "$(find "${SNAPSHOT_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'epoch-*-step-*' | wc -l)" -eq 4 ]]; then
    log "PHASE 2: 4 snapshots already exist - skipping training"
    return 0
  fi
  log "PHASE 2: starting 4B full SFT (this takes days)"
  local logf="${LOG_ROOT}/groundcua-4b-sft.log"
  source "${ROOT}/.venv-qwen-sft/bin/activate"
  GPU_IDS="${GPU_IDS}" bash "${SFT_ROOT}/scripts/sft_qwen3_4b_groundcua_full.sh" 2>&1 | tee "${logf}"
  local rc=${PIPESTATUS[0]}
  deactivate 2>/dev/null || true
  [[ ${rc} -ne 0 ]] && { log "ERROR: SFT failed (exit ${rc})"; return "${rc}"; }
  log "PHASE 2: training finished"
  return 0
}

# ----------------------------------------------------------------- PHASE 1.5
# Short run on the real recipe (zero2 + fused adam) to prove the training path
# works and that the milestone-snapshot callback produces loadable HF models
# before committing to a multi-day run.
SMOKE_DIR="${SFT_ROOT}/output/groundcua-qwen3-vl-4b-sft-smoke-bs1-ga4"
smoke_test() {
  if [[ -f "${LOG_ROOT}/groundcua-4b-smoke.ok" ]]; then
    log "PHASE 1.5: smoke test already passed - skipping"; return 0
  fi
  local smoke_jsonl="${ROOT}/datasets/groundcua/sft/qwen3vl_train_smoke.jsonl"
  [[ -f "${smoke_jsonl}" ]] || { log "ERROR: missing smoke JSONL ${smoke_jsonl}"; return 1; }
  log "PHASE 1.5: smoke test (20 steps, zero3 + adamw_torch_fused, snapshots on)"
  local logf="${LOG_ROOT}/groundcua-4b-smoke.log"
  rm -rf "${SMOKE_DIR}"
  ( source "${ROOT}/.venv-qwen-sft/bin/activate"
    GPU_IDS="${GPU_IDS}" \
    GROUND_CUA_SFT_SMOKE_JSONL="${smoke_jsonl}" \
    DEEPSPEED_CONFIG=./scripts/zero3.json \
    OPTIM=adamw_torch_fused \
    LOGGING_NAN_INF_FILTER=False \
    MAX_STEPS=20 GRAD_ACCUM_STEPS=4 \
    SAVE_STRATEGY=no SAVE_EVAL_SNAPSHOTS=True \
    OUTPUT_DIR="${SMOKE_DIR}" \
    bash "${SFT_ROOT}/scripts/sft_qwen3_4b_groundcua_smoke.sh" ) 2>&1 | tee "${logf}"
  local rc=${PIPESTATUS[0]}
  [[ ${rc} -ne 0 ]] && { log "ERROR: smoke run failed (exit ${rc})"; tail -40 "${logf}"; return "${rc}"; }

  log "PHASE 1.5: validating smoke results"
  "${ROOT}/.venv-qwen-sft/bin/python" - "${logf}" "${SMOKE_DIR}/eval_snapshots" <<'PY'
import json, re, sys
from pathlib import Path
logf, snapdir = Path(sys.argv[1]), Path(sys.argv[2])
text = logf.read_text(errors="ignore")
fail = []

# Capture nan/inf too: the previous pattern only matched digits, so a diverged
# run that logged 'nan' looked like "no losses" and a filtered one looked 0.0.
raw = re.findall(r"'loss': ([^,}]+)", text)
losses = []
for x in raw:
    try:
        losses.append(float(x.strip()))
    except ValueError:
        losses.append(float("nan"))
if not losses:
    print("    FAIL: no loss values in log"); sys.exit(1)

n_bad = sum(1 for x in losses if x != x or x in (float("inf"), float("-inf")))
n_zero = sum(1 for x in losses if x == 0.0)
print(f"    loss values      : {len(losses)} -> {[round(x,4) for x in losses[:3]]} ... {[round(x,4) for x in losses[-3:]]}")
if n_bad:
    fail.append(f"{n_bad} NaN/Inf losses")
if n_zero > len(losses) // 2:
    fail.append(f"{n_zero}/{len(losses)} losses are exactly 0.0 (diverged or masked labels)")
if len(set(round(x, 6) for x in losses)) == 1:
    fail.append("all losses identical (model not updating)")

first, last = losses[0], losses[-1]
half = max(1, len(losses) // 2)
early, late = sum(losses[:half]) / half, sum(losses[half:]) / max(1, len(losses) - half)
print(f"    loss trend       : first={first:.4f} last={last:.4f} | mean early={early:.4f} late={late:.4f}")
if late != late or late >= early:
    fail.append(f"loss not decreasing (early {early:.4f} -> late {late:.4f})")

gn = re.findall(r"'grad_norm': ([^,}]+)", text)
uniq = set(g.strip() for g in gn)
print(f"    grad_norm        : {len(gn)} values, {len(uniq)} distinct")
if gn and len(uniq) == 1:
    fail.append(f"grad_norm constant at {uniq.pop()} (gradients not flowing)")

if "out of memory" in text.lower() or "OutOfMemoryError" in text:
    fail.append("OOM in log")

snaps = sorted((p for p in snapdir.glob("epoch-*-step-*") if p.is_dir()),
               key=lambda q: int(q.name.rsplit("-", 1)[1])) if snapdir.is_dir() else []
print(f"    snapshots        : {[p.name for p in snaps]}")
if len(snaps) != 4:
    fail.append(f"expected 4 snapshots, got {len(snaps)}")

if snaps:
    import torch
    from safetensors import safe_open
    last_snap = snaps[-1]
    idx_file = last_snap / "model.safetensors.index.json"
    if not idx_file.is_file():
        fail.append(f"{last_snap.name}: no model.safetensors.index.json")
    else:
        idx = json.loads(idx_file.read_text())["weight_map"]
        checked = nan_n = 0
        for k in list(idx)[:8]:
            with safe_open(str(last_snap / idx[k]), "pt") as s:
                tt = s.get_tensor(k).float()
            checked += tt.numel()
            nan_n += int(torch.isnan(tt).sum() + torch.isinf(tt).sum())
        print(f"    snapshot weights : {nan_n:,} NaN/Inf out of {checked:,} checked")
        if nan_n:
            fail.append(f"snapshot weights contain {nan_n:,} NaN/Inf")

    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    try:
        m = Qwen3VLForConditionalGeneration.from_pretrained(str(last_snap), dtype="auto")
        AutoProcessor.from_pretrained(str(last_snap))
        print(f"    from_pretrained  : OK ({last_snap.name})")
        vis = sum(p.numel() for n, p in m.named_parameters() if "visual" in n and "merger" not in n)
        mrg = sum(p.numel() for n, p in m.named_parameters() if "merger" in n)
        llm = sum(p.numel() for n, p in m.named_parameters() if "language_model" in n)
        print(f"    params  vision={vis/1e6:.1f}M merger={mrg/1e6:.1f}M llm={llm/1e9:.2f}B")
        if not (vis > 0 and mrg > 0 and llm > 0):
            fail.append("a module group is missing from the snapshot")
    except Exception as exc:
        fail.append(f"from_pretrained({last_snap.name}): {type(exc).__name__}: {exc}")

if fail:
    print("    SMOKE TEST FAILED:")
    for f in fail:
        print(f"      - {f}")
    sys.exit(1)
print("    SMOKE TEST PASSED")
PY
  rc=$?
  if [[ ${rc} -eq 0 ]]; then
    touch "${LOG_ROOT}/groundcua-4b-smoke.ok"
    log "PHASE 1.5: passed; removing smoke output ($(du -sh "${SMOKE_DIR}" 2>/dev/null | cut -f1))"
    rm -rf "${SMOKE_DIR}"
  else
    log "ERROR: smoke validation failed - not starting full training"
  fi
  return "${rc}"
}

# ----------------------------------------------------------------- servers
pick_port() {
  local p
  for p in $(seq "${PORT_BASE:-8002}" "${PORT_MAX:-8020}"); do
    ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":${p}$" || { echo "${p}"; return 0; }
  done
  return 1
}

start_server() {
  local snapshot=$1 run_name=$2
  PORT=$(pick_port) || { log "ERROR: no free port"; return 1; }
  BASE_URL="http://127.0.0.1:${PORT}/v1"
  local logf="${ROOT}/.runtime/vllm-logs/${run_name}.log"
  log "starting vLLM for ${run_name} on port ${PORT} (TP=${VLLM_TP})"
  # PATH must carry the venv bin, not just an absolute path to the vllm entry
  # point: the workers shell out to `ninja` during torch.compile, and it only
  # exists in .venv-vllm/bin. Calling the absolute path alone leaves PATH
  # untouched and the compile dies with FileNotFoundError: 'ninja'.
  CUDA_VISIBLE_DEVICES="${GPU_IDS}" PATH="${ROOT}/.venv-vllm/bin:${PATH}" \
  setsid nohup "${ROOT}/.venv-vllm/bin/vllm" serve "${snapshot}" \
    --served-model-name "${MODEL_ALIAS}" \
    --tensor-parallel-size "${VLLM_TP}" \
    --dtype bfloat16 \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --max-model-len 262144 \
    --host 127.0.0.1 --port "${PORT}" \
    > "${logf}" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    curl -sf "${BASE_URL}/models" >/dev/null 2>&1 && {
      # confirm the served weights really are this snapshot
      local root_path
      root_path=$(curl -s "${BASE_URL}/models" | "${ROOT}/.venv-qwen-sft/bin/python" -c \
        "import json,sys; print(json.load(sys.stdin)['data'][0].get('root',''))" 2>/dev/null)
      if [[ "${root_path}" != "${snapshot}" ]]; then
        log "ERROR: server is serving '${root_path}', expected '${snapshot}'"
        stop_server; return 1
      fi
      log "  vLLM ready, verified snapshot"
      return 0
    }
    kill -0 "${SERVER_PID}" 2>/dev/null || { log "ERROR: vLLM died"; tail -40 "${logf}"; return 1; }
    sleep 10
  done
  log "ERROR: vLLM not ready in time"; tail -40 "${logf}"; stop_server; return 1
}

# ----------------------------------------------------------------- helpers
snapshots() {
  find "${SNAPSHOT_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'epoch-*-step-*' -printf '%f\n' 2>/dev/null |
    sort -t- -k4,4n
}
step_of() { sed -n 's/.*-step-\([0-9][0-9]*\)$/\1/p' <<< "$1"; }

is_groundcua_complete() {
  "${ROOT}/.venv-qwen-sft/bin/python" - "$1" <<'PY'
import json, sys
from pathlib import Path
p = Path("results/groundcua") / sys.argv[1] / "summary.json"
sys.exit(0 if p.exists() and json.loads(p.read_text()).get("status") == "complete" else 1)
PY
}

is_general_complete() {
  "${ROOT}/.venv-qwen-sft/bin/python" - "$1" <<'PY'
import json, sys
from pathlib import Path
run = sys.argv[1]
for d in ("easy/ifeval", "hard/mmlu-pro", "extreme/aime-25", "VLM-benchmark/mmmu-pro"):
    p = Path(d) / "results" / run / "summary.json"
    if not p.exists() or json.loads(p.read_text()).get("status") != "complete":
        sys.exit(1)
sys.exit(0)
PY
}

# ----------------------------------------------------------------- main
log "============================================================"
log "GroundCUA 4B pipeline"
log "  output    : ${OUTPUT_DIR}"
log "  snapshots : ${SNAPSHOT_DIR}"
log "  train     : ${TRAIN_JSONL}"
log "  val       : ${VAL_PARQUET}"
log "============================================================"

if [[ "${SKIP_GPU_WAIT}" != "1" ]]; then wait_for_ready; else wait_for_data; log "PHASE 0b: GPU wait skipped"; fi

check_data || { log "ABORT: prepared data does not match the 8B run"; exit 1; }
log "PHASE 1: final configuration"
print_config_table || { log "ABORT: configuration mismatch"; exit 1; }

smoke_test || exit 1
run_sft || exit 1

mapfile -t SNAPS < <(snapshots)
if [[ "${#SNAPS[@]}" -ne 4 ]]; then
  log "ERROR: expected 4 snapshots, found ${#SNAPS[@]}"
  printf '  %s\n' "${SNAPS[@]:-}"
  exit 1
fi
log "snapshots: ${SNAPS[*]}"

log "============================================================"
log "PHASE 3: GroundCUA validation (8,000 held-out examples)"
log "============================================================"
for name in "${SNAPS[@]}"; do
  step=$(step_of "${name}"); run_name="GroundCUA-step${step}-4B"
  if is_groundcua_complete "${run_name}"; then log "[skip] ${run_name} already complete"; continue; fi
  start_server "${SNAPSHOT_DIR}/${name}" "${run_name}" || exit 1
  "${ROOT}/.venv-qwen-sft/bin/python" scripts/eval_groundcua_val.py \
    --parquet "${VAL_PARQUET}" --base-url "${BASE_URL}" --model "${MODEL_ALIAS}" \
    --temperature 0 --concurrency "${GROUND_CUA_CONCURRENCY}" --run-name "${run_name}"
  rc=$?
  stop_server
  [[ ${rc} -ne 0 ]] && { log "ERROR: GroundCUA eval failed for ${run_name}"; exit ${rc}; }
done

log "============================================================"
log "PHASE 4: general benchmarks (IFEval / MMLU-Pro / AIME-25 / MMMU-Pro)"
log "============================================================"
for name in "${SNAPS[@]}"; do
  step=$(step_of "${name}"); run_name="GroundCUA-step${step}-4B"
  if is_general_complete "${run_name}"; then log "[skip] ${run_name} already complete"; continue; fi
  start_server "${SNAPSHOT_DIR}/${name}" "${run_name}" || exit 1
  BASE_URL="${BASE_URL}" MODEL="${MODEL_ALIAS}" bash run_selected_temp0.sh "${run_name}"
  rc=$?
  stop_server
  [[ ${rc} -ne 0 ]] && { log "ERROR: benchmarks failed for ${run_name}"; exit ${rc}; }
done

log "============================================================"
log "PHASE 5: summary"
log "============================================================"
RUNS=(); for name in "${SNAPS[@]}"; do RUNS+=("GroundCUA-step$(step_of "${name}")-4B"); done
"${ROOT}/.venv-text-eval/bin/python" scripts/show_benchmark_table.py "${RUNS[@]}" --details || true
echo
echo "GroundCUA validation:"
for f in results/groundcua/GroundCUA-step*-4B/summary.json; do
  [[ -f "${f}" ]] || continue
  "${ROOT}/.venv-qwen-sft/bin/python" - "${f}" <<'PY'
import json, sys
x = json.load(open(sys.argv[1]))
m = x["metrics"]
print(f"  {x['run_name']}: accuracy={m['accuracy']:.2f} format={m['format_rate']:.2f} n={x['num_samples']}")
PY
done
log "pipeline complete"
