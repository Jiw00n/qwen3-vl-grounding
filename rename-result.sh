#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Usage:
#   ./rename-result.sh <original-exp-name> <target-exp-name>
#
# Example:
#   ./rename-result.sh \
#       screenspot-v2-step60-temp0 \
#       screenspot-v2-grpo-step60-temp0
# ============================================================

if [ "$#" -ne 2 ]; then
    echo "Usage:"
    echo "  $0 <original-exp-name> <target-exp-name>"
    exit 1
fi

ORIGINAL_EXP_NAME="$1"
TARGET_EXP_NAME="$2"

if [ -z "$ORIGINAL_EXP_NAME" ] || [ -z "$TARGET_EXP_NAME" ]; then
    echo "ERROR: experiment names must not be empty."
    exit 1
fi

if [ "$ORIGINAL_EXP_NAME" = "$TARGET_EXP_NAME" ]; then
    echo "ERROR: original and target experiment names are identical."
    exit 1
fi

# 스크립트가 프로젝트 root에 있다고 가정
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

EXP_FOLDERS=(
    "easy"
    "hard"
    "extreme"
    "VLM-benchmark"
)

declare -a FOUND_PATHS=()

echo "============================================================"
echo "Rename benchmark result"
echo "============================================================"
echo "Original : $ORIGINAL_EXP_NAME"
echo "Target   : $TARGET_EXP_NAME"
echo "Root     : $ROOT"
echo


# ============================================================
# 1. 먼저 전체 검사
#
# 실제 존재하는 original result만 수집하고,
# target result가 이미 존재하면 작업 시작 전에 종료한다.
# ============================================================

for folder in "${EXP_FOLDERS[@]}"; do

    [ -d "$folder" ] || continue

    for dataset_dir in "$folder"/*; do

        [ -d "$dataset_dir" ] || continue

        results_dir="$dataset_dir/results"

        [ -d "$results_dir" ] || continue

        original_path="$results_dir/$ORIGINAL_EXP_NAME"
        target_path="$results_dir/$TARGET_EXP_NAME"

        if [ ! -d "$original_path" ]; then
            continue
        fi

        if [ -e "$target_path" ]; then
            echo "ERROR: target already exists:"
            echo "  $target_path"
            echo
            echo "Nothing has been modified."
            exit 1
        fi

        FOUND_PATHS+=("$original_path")
    done
done


if [ "${#FOUND_PATHS[@]}" -eq 0 ]; then
    echo "ERROR: no result directory found for:"
    echo "  $ORIGINAL_EXP_NAME"
    exit 1
fi


echo "Found ${#FOUND_PATHS[@]} result directories:"
printf '  %s\n' "${FOUND_PATHS[@]}"
echo


# ============================================================
# 2. 각 result directory 내부 텍스트 수정
#
# Python을 사용하는 이유:
# - sed regex escaping 문제 없음
# - experiment name에 /, ., [, ] 등이 들어가도 안전
# - UTF-8 text file만 수정
# - binary file은 자동 skip
# ============================================================

for original_path in "${FOUND_PATHS[@]}"; do

    results_dir="$(dirname "$original_path")"
    target_path="$results_dir/$TARGET_EXP_NAME"

    echo "------------------------------------------------------------"
    echo "Processing:"
    echo "  $original_path"
    echo

    ORIGINAL_EXP_NAME="$ORIGINAL_EXP_NAME" \
    TARGET_EXP_NAME="$TARGET_EXP_NAME" \
    EXP_PATH="$original_path" \
    python3 - <<'PY'
import os
from pathlib import Path

original = os.environ["ORIGINAL_EXP_NAME"]
target = os.environ["TARGET_EXP_NAME"]
root = Path(os.environ["EXP_PATH"])

modified = 0

for path in root.rglob("*"):
    if not path.is_file():
        continue

    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        # binary/non-UTF8 file
        continue

    if original not in text:
        continue

    new_text = text.replace(original, target)

    # atomic-ish replacement
    tmp = path.with_name(path.name + ".rename_tmp")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(path)

    modified += 1
    print(f"  UPDATED: {path}")

print(f"  Modified text files: {modified}")
PY


    # ========================================================
    # 3. result directory 이름 변경
    # ========================================================

    mv -- "$original_path" "$target_path"

    echo "  RENAMED:"
    echo "    $original_path"
    echo "      ->"
    echo "    $target_path"
    echo

done


echo "============================================================"
echo "Done."
echo
echo "Renamed:"
echo "  $ORIGINAL_EXP_NAME"
echo "    ->"
echo "  $TARGET_EXP_NAME"
echo
echo "Affected result directories: ${#FOUND_PATHS[@]}"
echo "============================================================"

./show_benchmark_table.sh
