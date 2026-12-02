#!/usr/bin/env bash
set -euo pipefail

BRANCH="$1"

RESULT_DIRS=(
    "easy/ifeval/results"
    "easy/mmlu-redux/results"
    "extreme/aime-25/results"
    "extreme/hmmt-25/results"
    "hard/mmlu-pro/results"
    "hard/supergpqa/results"
    "VLM-benchmark/mmmu-pro/results"
)

echo "Import results from branch: $BRANCH"

git fetch origin

git switch main
git pull --ff-only origin main

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

# 해당 branch에서 결과 폴더만 추출
git archive "origin/$BRANCH" "${RESULT_DIRS[@]}" | tar -x -C "$TMP_DIR"

# 기존 파일과 충돌 검사
for DIR in "${RESULT_DIRS[@]}"; do
    if [ ! -d "$TMP_DIR/$DIR" ]; then
        continue
    fi

    while IFS= read -r -d '' SRC; do
        REL="${SRC#$TMP_DIR/}"
        DST="./$REL"

        if [ -f "$DST" ]; then
            if ! cmp -s "$SRC" "$DST"; then
                echo "ERROR: result collision detected"
                echo "  $REL"
                echo
                echo "main에 이미 다른 내용의 파일이 존재합니다."
                exit 1
            fi
        fi
    done < <(find "$TMP_DIR/$DIR" -type f -print0)
done

# 충돌이 없으면 복사
for DIR in "${RESULT_DIRS[@]}"; do
    if [ -d "$TMP_DIR/$DIR" ]; then
        mkdir -p "$DIR"
        cp -a "$TMP_DIR/$DIR/." "$DIR/"
    fi
done

git add "${RESULT_DIRS[@]}"

if git diff --cached --quiet; then
    echo "No new results."
    exit 0
fi

git commit -m "Import experiment results from $BRANCH"

echo "Done."
echo "Review the commit and then run:"
echo "  git push origin main"
