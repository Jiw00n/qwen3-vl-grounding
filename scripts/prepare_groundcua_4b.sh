#!/usr/bin/env bash
# End-to-end GroundCUA data preparation for the 4B SFT run.
#
#   1. stage + extract the official instruction_tuning archive
#   2. run the coworker's prepare_groundcua.py (seed 42, screenshot-level split)
#   3. verify row counts and train/validation screenshot leakage
#   4. convert train.parquet into the Qwen3-VL SFT JSONL (+ a 1000-row smoke file)
#
# Steps 1-2 are the expensive ones and are skipped when their outputs exist.
set -euo pipefail

ROOT="${QWEN3_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
export QWEN3_PROJECT_ROOT="${ROOT}"
D="${ROOT}/datasets/groundcua"
PY="${ROOT}/.venv-qwen-sft/bin/python"

cd "${ROOT}"

echo "============================================================"
echo "GroundCUA preparation (4B)"
echo "  project root : ${ROOT}"
echo "  data root    : ${D}"
echo "============================================================"

# ---------------------------------------------------------------- 1. archive
ARCHIVE_DIR="${D}/instruction_tuning"
ARCHIVE="${ARCHIVE_DIR}/instruction_tuning.tar.gz"
mkdir -p "${ARCHIVE_DIR}"
if [[ -f "${D}/instruction_tuning.tar.gz" && ! -f "${ARCHIVE}" ]]; then
  echo "[1] moving archive into ${ARCHIVE_DIR}/"
  mv "${D}/instruction_tuning.tar.gz" "${ARCHIVE}"
fi
[[ -f "${ARCHIVE}" ]] || { echo "ERROR: archive missing: ${ARCHIVE}"; exit 1; }

if [[ ! -d "${D}/instruction_tuning/groundcua_data" ]]; then
  echo "[1] extracting $(du -h "${ARCHIVE}" | cut -f1) archive..."
  tar -xzf "${ARCHIVE}" -C "${ARCHIVE_DIR}"
else
  echo "[1] archive already extracted"
fi
echo "    contents:"
find "${ARCHIVE_DIR}" -maxdepth 2 -mindepth 1 -not -name '*.tar.gz' -printf '      %P\n' | sort | head -20

# ---------------------------------------------------------------- 2. split
if [[ -f "${D}/easyr1/train.parquet" && -f "${D}/easyr1/validation.parquet" ]]; then
  echo "[2] parquet splits already present; skipping prepare_groundcua.py"
else
  echo "[2] running prepare_groundcua.py (seed 42, screenshot-level split)..."
  "${PY}" "${ROOT}/easyr1/tools/prepare_groundcua.py"
fi

# ---------------------------------------------------------------- 3. verify
echo "[3] verifying splits..."
"${PY}" - <<'PY'
import json, os, sys
from pathlib import Path
import pyarrow.parquet as pq

root = Path(os.environ["QWEN3_PROJECT_ROOT"])
out = root / "datasets/groundcua/easyr1"
EXPECT = {"train.parquet": 623498, "validation.parquet": 8000}

ok = True
counts = {}
for name in ("train.parquet", "validation_full.parquet", "validation.parquet"):
    p = out / name
    if not p.is_file():
        print(f"    MISSING {p}")
        ok = False
        continue
    t = pq.ParquetFile(p)
    n = t.metadata.num_rows
    counts[name] = n
    exp = EXPECT.get(name)
    mark = "" if exp is None else ("  OK" if n == exp else f"  *** expected {exp} ***")
    print(f"    {name:26} {n:>8,} rows  cols={t.schema_arrow.names}{mark}")
    if exp is not None and n != exp:
        ok = False

# screenshot-level leakage check: the image path identifies the screenshot
def images(name):
    s = set()
    f = pq.ParquetFile(out / name)
    for b in f.iter_batches(batch_size=8192, columns=["images"]):
        for v in b.to_pydict()["images"]:
            s.add(v[0] if isinstance(v, list) else v)
    return s

tr = images("train.parquet")
va = images("validation.parquet")
vaf = images("validation_full.parquet")
inter = tr & va
inter_full = tr & vaf
print(f"    train screenshots      : {len(tr):,}")
print(f"    validation screenshots : {len(va):,}")
print(f"    leakage train∩val      : {len(inter)}")
print(f"    leakage train∩val_full : {len(inter_full)}")
if inter or inter_full:
    ok = False
    for x in list(inter)[:5]:
        print(f"      LEAK {x}")

mf = out / "manifest.json"
if mf.is_file():
    m = json.loads(mf.read_text())
    print(f"    manifest seed={m.get('seed')} split_ratio={m.get('split_ratio')}")
    print(f"    manifest usable={m.get('usable_instruction_count'):,} excluded={m.get('excluded_count'):,}")
    print(f"    split_rule: {m.get('split_rule')}")

steps = None
if counts.get("train.parquet"):
    import math
    per_epoch = math.ceil(math.ceil(counts["train.parquet"] / 4) / 32)
    steps = per_epoch * 2
    print(f"    derived max_steps      : {steps}  (milestones {steps//4}, {steps//2}, {3*steps//4}, {steps})")
    if steps != 9744:
        print("    *** max_steps != 9744 (8B run) ***")
        ok = False

sys.exit(0 if ok else 1)
PY
VERIFY_RC=$?
if [[ ${VERIFY_RC} -ne 0 ]]; then
  echo "VERIFICATION FAILED - not producing training data."
  exit 1
fi

# ---------------------------------------------------------------- 4. jsonl
SFT_DIR="${D}/sft"
mkdir -p "${SFT_DIR}"
CONVERTER="${ROOT}/qwen3-vl-src/qwen-vl-finetune/tools/prepare_groundcua_sft.py"

if [[ ! -f "${SFT_DIR}/qwen3vl_train.jsonl" ]]; then
  echo "[4] converting train.parquet -> JSONL..."
  "${PY}" "${CONVERTER}" \
    --input "${D}/easyr1/train.parquet" \
    --output "${SFT_DIR}/qwen3vl_train.jsonl"
else
  echo "[4] train JSONL already present"
fi

if [[ ! -f "${SFT_DIR}/qwen3vl_train_smoke.jsonl" ]]; then
  echo "[4] building 1000-row smoke JSONL..."
  "${PY}" "${CONVERTER}" \
    --input "${D}/easyr1/train.parquet" \
    --output "${SFT_DIR}/qwen3vl_train_smoke.jsonl" \
    --limit 1000
fi

echo
echo "[5] final state"
wc -l "${SFT_DIR}"/*.jsonl | sed 's/^/    /'
for m in "${SFT_DIR}"/*.manifest.json; do
  [[ -f "${m}" ]] || continue
  "${PY}" -c "
import json,sys; d=json.load(open('${m}'))
print(f\"    {'${m}'.split('/')[-1]:40} written={d['rows_written']:,} skipped={d['rows_skipped']} errors={d['errors']}\")"
done
echo
echo "    first JSONL record (truncated):"
head -c 700 "${SFT_DIR}/qwen3vl_train.jsonl" | sed 's/^/      /'
echo
echo "============================================================"
echo "GroundCUA preparation COMPLETE"
echo "============================================================"
