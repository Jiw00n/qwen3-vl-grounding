#!/usr/bin/env python3

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BENCHMARKS = {
    "IFEval": ROOT / "easy/ifeval/results",
    "MMLU-Redux": ROOT / "easy/mmlu-redux/results",
    "MMLU-Pro": ROOT / "hard/mmlu-pro/results",
    "SuperGPQA": ROOT / "hard/supergpqa/results",
    "AIME-25": ROOT / "extreme/aime-25/results",
    "HMMT-25": ROOT / "extreme/hmmt-25/results",
}

BASE_MODEL_TAG = "Qwen--Qwen3-VL-4B-Instruct"
# 8B 기준 로컬 측정값(80.46875)이었음. 4B base GUI 점수는 아직 측정 전.
BASE_GUI = None


def find_latest_complete_summary(results_dir: Path):
    candidates = []

    if not results_dir.exists():
        return None, None

    for run_dir in results_dir.iterdir():
        if not run_dir.is_dir():
            continue

        if BASE_MODEL_TAG not in run_dir.name:
            continue

        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue

        try:
            with summary_path.open() as f:
                summary = json.load(f)
        except Exception:
            continue

        if summary.get("status") != "complete":
            continue

        candidates.append((run_dir.name, summary_path, summary))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: x[0])
    _, summary_path, summary = candidates[-1]

    return summary_path, summary


def extract_score(summary):
    primary_metric = summary.get("primary_metric")
    metrics = summary.get("metrics", {})

    if primary_metric in metrics:
        return float(metrics[primary_metric])

    # fallback
    if "accuracy" in metrics:
        return float(metrics["accuracy"])

    # 혹시 primary metric이 최상위에 저장된 경우
    if primary_metric and primary_metric in summary:
        return float(summary[primary_metric])

    raise ValueError(
        f"Cannot find primary metric={primary_metric!r} "
        f"in metrics={list(metrics.keys())}"
    )


scores = {}
sources = {}

for name, result_dir in BENCHMARKS.items():
    summary_path, summary = find_latest_complete_summary(result_dir)

    if summary is None:
        scores[name] = None
        sources[name] = None
        continue

    scores[name] = extract_score(summary)
    sources[name] = summary_path


text_scores = [x for x in scores.values() if x is not None]

if len(text_scores) == len(BENCHMARKS):
    avg = sum(text_scores) / len(text_scores)
else:
    avg = None


def fmt(x):
    return "-" if x is None else f"{x:.2f}"


print()
print("| Model | GUI | IFEval | MMLU-Redux | MMLU-Pro | SuperGPQA | AIME-25 | HMMT-25 | w/o GUI Avg |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
print(
    f"| Base "
    f"| {fmt(BASE_GUI)} "
    f"| {fmt(scores['IFEval'])} "
    f"| {fmt(scores['MMLU-Redux'])} "
    f"| {fmt(scores['MMLU-Pro'])} "
    f"| {fmt(scores['SuperGPQA'])} "
    f"| {fmt(scores['AIME-25'])} "
    f"| {fmt(scores['HMMT-25'])} "
    f"| {fmt(avg)} |"
)

print()
print("Sources:")
for name, path in sources.items():
    print(f"- {name}: {path if path else 'NOT FOUND'}")
