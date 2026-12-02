#!/usr/bin/env bash
# Wrapper: retry the GroundCUA downloader until every file is present.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${GROUNDCUA_RAW:-${ROOT}/datasets/groundcua/raw}
mkdir -p "${DEST}"
for attempt in $(seq 1 "${MAX_ATTEMPTS:-30}"); do
  echo "===== attempt ${attempt} ($(date '+%H:%M:%S')) ====="
  "${ROOT}/.venv-text-eval/bin/python" "${ROOT}/scripts/download_groundcua.py" \
    --dest "${DEST}" --workers "${WORKERS:-8}" && { echo "ALL DONE"; break; }
  echo "incomplete; sleeping 120s"
  sleep 120
done
du -sh "${DEST}" 2>/dev/null
