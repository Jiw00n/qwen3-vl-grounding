#!/usr/bin/env bash
# Independent failure watcher for groundcua_4b_pipeline.sh.
#
# Runs detached from the pipeline and from any interactive session, so it still
# reports when the pipeline dies overnight. It never touches the pipeline's own
# script file: editing a script bash is still executing can corrupt execution,
# because bash re-reads the file by byte offset as it goes.
#
# Watches for three things the pipeline itself does not report:
#   - an ERROR: line in the log
#   - the pipeline process exiting without logging "pipeline complete"
#   - genuine inactivity for STALL_MIN minutes (a hung eval or a dead vLLM)
#
# Inactivity is NOT judged from the pipeline log alone. The eval scripts write
# progress through a pipe, so Python block-buffers it into 8 KB chunks; one
# chunk is ~370 progress lines, which on MMLU-Pro can take well over an hour to
# fill. A size-based check reported two false stalls while the run was healthy.
# Activity is therefore the OR of: pipeline log growth, vLLM request-log growth
# (vLLM logs every request immediately), and GPU utilization above GPU_IDLE_PCT.
#
# Usage:
#   scripts/watch_pipeline.sh <pipeline-pid> [log-file]
# Env:
#   NOTIFY_EMAIL  recipient (default: the invoking user's local mailbox)
#   POLL_SEC      poll interval, default 60
#   STALL_MIN     minutes of no activity at all before reporting, default 45
#   GPU_IDS       GPUs the run owns, default 0,1,2,3
#   GPU_IDLE_PCT  utilization at or below this counts as idle, default 5
set -uo pipefail

PID=${1:?usage: watch_pipeline.sh <pipeline-pid> [log-file]}
ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG=${2:-${ROOT}/.runtime/logs/groundcua-4b-pipeline-zero3.log}
STATUS_DIR="${ROOT}/.runtime/logs"
NOTIFY_EMAIL=${NOTIFY_EMAIL:-$(id -un)}
POLL_SEC=${POLL_SEC:-60}
STALL_MIN=${STALL_MIN:-45}
GPU_IDS=${GPU_IDS:-0,1,2,3}
GPU_IDLE_PCT=${GPU_IDLE_PCT:-5}
VLLM_LOG_DIR="${ROOT}/.runtime/vllm-logs"
SELF_LOG="${STATUS_DIR}/pipeline-watcher.log"

# Bytes across the pipeline log plus every vLLM server log, so a burst in
# either one counts as activity.
activity_bytes() {
  local total
  total=$(stat -c %s "${LOG}" 2>/dev/null || echo 0)
  local f
  for f in "${VLLM_LOG_DIR}"/*.log; do
    [[ -f "${f}" ]] || continue
    total=$(( total + $(stat -c %s "${f}" 2>/dev/null || echo 0) ))
  done
  echo "${total}"
}

# True while any owned GPU is doing real work.
gpu_busy() {
  local u
  u=$(nvidia-smi --id="${GPU_IDS}" --query-gpu=utilization.gpu \
        --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
  [[ -n "${u}" ]] && [[ "${u}" -gt "${GPU_IDLE_PCT}" ]]
}

wlog() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" >> "${SELF_LOG}"; }

notify() {
  local state=$1 detail=$2
  local marker="${STATUS_DIR}/pipeline-STATUS.${state}"
  {
    echo "GroundCUA 4B pipeline: ${state}"
    echo
    echo "Host:     $(hostname)"
    echo "Time:     $(date --iso-8601=seconds)"
    echo "PID:      ${PID}"
    echo "Detail:   ${detail}"
    echo "Log:      ${LOG}"
    echo
    echo "--- last 60 log lines ---"
    tr '\r' '\n' < "${LOG}" 2>/dev/null | grep -av '9744 \[' | tail -60
  } > "${marker}"

  wlog "${state}: ${detail}"
  mail -s "[GroundCUA 4B] pipeline ${state} - $(hostname)" "${NOTIFY_EMAIL}" \
    < "${marker}" 2>>"${SELF_LOG}" || wlog "mail to ${NOTIFY_EMAIL} failed"
}

# Only count ERROR lines that appear after the watcher starts, so the log's
# existing history (it is opened with tee -a) does not fire immediately.
baseline_errors=$(grep -ac 'ERROR:' "${LOG}" 2>/dev/null || echo 0)
last_size=$(activity_bytes)
last_growth=$(date +%s)
stalled_reported=0

wlog "watching pid ${PID}, log ${LOG} (baseline ERROR lines: ${baseline_errors}, notify: ${NOTIFY_EMAIL})"

while true; do
  # Process gone: decide success vs failure from the final log line.
  if ! kill -0 "${PID}" 2>/dev/null; then
    sleep 5   # let the last writes land
    if grep -aq 'pipeline complete' "${LOG}" 2>/dev/null; then
      notify DONE "pipeline finished and logged 'pipeline complete'"
    else
      notify FAILED "pipeline process ${PID} exited without logging 'pipeline complete'"
    fi
    exit 0
  fi

  now=$(grep -ac 'ERROR:' "${LOG}" 2>/dev/null || echo 0)
  if [[ "${now}" -gt "${baseline_errors}" ]]; then
    notify FAILED "$(( now - baseline_errors )) new ERROR line(s) in the log"
    baseline_errors=${now}
  fi

  size=$(activity_bytes)
  if [[ "${size}" -ne "${last_size}" ]] || gpu_busy; then
    last_size=${size}; last_growth=$(date +%s); stalled_reported=0
  elif [[ "${stalled_reported}" -eq 0 ]] \
    && [[ $(( ($(date +%s) - last_growth) / 60 )) -ge "${STALL_MIN}" ]]; then
    notify STALLED "no log growth and GPUs <=${GPU_IDLE_PCT}% for ${STALL_MIN} min; pipeline still running"
    stalled_reported=1
  fi

  sleep "${POLL_SEC}"
done
