#!/usr/bin/env bash
# Wait for the GroundCUA download to finish, then run data preparation.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"
D="${ROOT}/datasets/groundcua"
log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

log "waiting for download to complete (51,175 json + 51,175 png + archive)"
while true; do
  J=$(find "${D}/data" -name '*.json' 2>/dev/null | wc -l)
  P=$(find "${D}/images" -name '*.png' 2>/dev/null | wc -l)
  A=0
  [[ -f "${D}/instruction_tuning.tar.gz" || -f "${D}/instruction_tuning/instruction_tuning.tar.gz" ]] && A=1
  if [[ "${J}" -ge 51175 && "${P}" -ge 51175 && "${A}" -eq 1 ]]; then
    log "download complete: json=${J} png=${P} archive=yes"
    break
  fi
  log "  json=${J}/51175 png=${P}/51175 archive=${A}"
  sleep 300
done

log "running preparation"
bash "${ROOT}/scripts/prepare_groundcua_4b.sh"
rc=$?
log "preparation exit=${rc}"
exit ${rc}
