#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from rich.console import Console
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]

# 현재 사용하는 benchmark suite.
# MMMU-Pro가 준비되면 config.json / results만 있으면 자동으로 읽힘.
BENCHMARKS = [
    {
        "id": "ifeval",
        "display": "IFEval",
        "group": "text",
        "path": ROOT / "easy" / "ifeval",
    },
    {
        "id": "mmlu-pro",
        "display": "MMLU-Pro",
        "group": "text",
        "path": ROOT / "hard" / "mmlu-pro",
    },
    {
        "id": "aime-25",
        "display": "AIME-25",
        "group": "text",
        "path": ROOT / "extreme" / "aime-25",
    },
    {
        "id": "mmmu-pro",
        "display": "MMMU-Pro (VLM)",
        "group": "vlm",
        "path": ROOT / "VLM-benchmark" / "mmmu-pro",
    },
]


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception as e:
        raise RuntimeError(f"Failed to read {path}: {e}") from e


def get_primary_metric(benchmark):
    config_path = benchmark["path"] / "config.json"

    if not config_path.exists():
        return "accuracy"

    config = load_json(config_path)
    return config.get("primary_metric", "accuracy")


def get_score(summary, primary_metric):
    """
    Current text benchmark summary format:
        {
            "status": "complete",
            "metrics": {...},
            "primary_metric": "...",
            ...
        }

    MMMU-Pro runner가 같은 구조를 사용하면 그대로 동작.
    """
    metrics = summary.get("metrics", {})

    # summary 자체에 primary_metric이 있으면 그것을 우선.
    metric = summary.get("primary_metric", primary_metric)

    value = metrics.get(metric)

    # VLM runner가 단순 {"accuracy": ...} 형태로 저장하는 경우도 허용.
    if value is None:
        value = summary.get(metric)

    return value, metric


def discover_result_index():
    """
    summary.json의 run_name을 기준으로 각 benchmark 결과 디렉터리를 인덱싱한다.

    디렉터리 이름은 식별자로 사용하지 않는다. 같은 benchmark 안에서
    동일한 run_name이 두 개 이상 발견되면 어느 결과를 써야 할지
    모호하므로 즉시 오류로 처리한다.
    """
    index = {benchmark["id"]: {} for benchmark in BENCHMARKS}

    for benchmark in BENCHMARKS:
        results_dir = benchmark["path"] / "results"

        if not results_dir.exists():
            continue

        benchmark_index = index[benchmark["id"]]

        for result_dir in results_dir.iterdir():
            if not result_dir.is_dir() or result_dir.name == "archive":
                continue

            summary_path = result_dir / "summary.json"
            if not summary_path.exists():
                continue

            summary = load_json(summary_path)
            run_name = summary.get("run_name")

            if not isinstance(run_name, str) or not run_name.strip():
                # run_name이 없는 결과는 경로명으로 추측하지 않는다.
                continue

            run_name = run_name.strip()

            if run_name in benchmark_index:
                other = benchmark_index[run_name]
                raise RuntimeError(
                    f"Duplicate run_name={run_name!r} in "
                    f"{benchmark['display']}:\n"
                    f"  {other}\n"
                    f"  {result_dir}"
                )

            benchmark_index[run_name] = result_dir

    return index


def discover_runs(result_index=None):
    if result_index is None:
        result_index = discover_result_index()

    runs = set()

    for benchmark in BENCHMARKS:
        runs.update(result_index[benchmark["id"]].keys())

    return sorted(runs)


def read_result(benchmark, run_name, result_index=None):
    if result_index is None:
        result_index = discover_result_index()

    result_dir = result_index[benchmark["id"]].get(run_name)

    if result_dir is None:
        return None

    summary_path = result_dir / "summary.json"
    metadata_path = result_dir / "metadata.json"

    summary = load_json(summary_path)
    metadata = load_json(metadata_path) if metadata_path.exists() else {}

    primary_metric = get_primary_metric(benchmark)
    score, metric = get_score(summary, primary_metric)

    return {
        "score": score,
        "metric": metric,
        "status": summary.get("status", "unknown"),
        # Model은 metadata.json의 model만 사용한다.
        "model": metadata.get("model") or "-",
        "temperature": (
            metadata.get("generation", {}).get("temperature")
            if isinstance(metadata.get("generation"), dict)
            else None
        ),
        "path": summary_path,
        "result_dir": result_dir,
    }


def format_score(result, decimals=2):
    if result is None:
        return "-"

    value = result["score"]

    if value is None:
        return "-"

    try:
        text = f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        text = str(value)

    # incomplete 결과는 눈에 띄게 표시
    if result["status"] != "complete":
        text += "†"

    return text


def make_rows(run_names, decimals=2, result_index=None):
    if result_index is None:
        result_index = discover_result_index()

    rows = []

    for run_name in run_names:
        results = {
            b["id"]: read_result(b, run_name, result_index)
            for b in BENCHMARKS
        }

        models = {
            result["model"]
            for result in results.values()
            if result is not None and result["model"] != "-"
        }

        if len(models) == 1:
            model = next(iter(models))
        elif len(models) == 0:
            model = "-"
        else:
            # 동일 run_name인데 benchmark별 metadata.model이 다르면
            # 숨기지 않고 명시적으로 보여준다.
            model = " / ".join(sorted(models))

        row = {
            "Model": model,
            "Run": run_name,
        }

        for benchmark in BENCHMARKS:
            row[benchmark["display"]] = format_score(
                results[benchmark["id"]],
                decimals,
            )

        # Text Avg는 세 개가 모두 존재하고 숫자일 때만 계산.
        text_scores = []

        text_complete = True

        for benchmark in BENCHMARKS:
            if benchmark["group"] != "text":
                continue

            result = results[benchmark["id"]]

            if (
                result is None
                or result["score"] is None
                or result["status"] != "complete"
            ):
                text_complete = False
                break

            try:
                text_scores.append(float(result["score"]))
            except (TypeError, ValueError):
                text_complete = False
                break

        if text_complete and text_scores:
            row["Text Avg"] = f"{mean(text_scores):.{decimals}f}"
        else:
            row["Text Avg"] = "-"

        rows.append(row)

    return rows


def find_base_row(rows):
    """
    Delta 기준 row를 찾는다.

    규칙:
    - Run 이름이 대문자 'Base'로 시작하는 row를 baseline으로 사용한다.
      예: Base-4B, Base-8B, Base-GroundCUA
    - 한 Model group 안에 Base* row가 둘 이상이면 모호하므로 오류로 처리한다.
    - 없으면 delta를 표시하지 않는다.
    """
    candidates = [
        row for row in rows
        if isinstance(row.get("Run"), str)
        and row["Run"].startswith("Base")
    ]

    if len(candidates) > 1:
        names = ", ".join(row["Run"] for row in candidates)
        model = rows[0].get("Model", "-") if rows else "-"
        raise RuntimeError(
            f"Multiple Base runs found for model {model!r}: {names}"
        )

    return candidates[0] if candidates else None


def markdown_table(rows):
    headers = [
        "Model",
        "Run",
        *[b["display"] for b in BENCHMARKS],
        "Text Avg",
    ]

    lines = []

    lines.append(
        "| " + " | ".join(headers) + " |"
    )

    lines.append(
        "| "
        + " | ".join(
            ["---", "---"] + ["---:" for _ in headers[2:]]
        )
        + " |"
    )

    for row in rows:
        lines.append(
            "| "
            + " | ".join(str(row.get(h, "-")) for h in headers)
            + " |"
        )

    return "\n".join(lines)

def group_rows_by_model(rows):
    """Model 값 기준으로 row를 묶는다. 입력 순서는 각 group 안에서 유지한다."""
    groups = {}

    for row in rows:
        model = row.get("Model", "-")
        groups.setdefault(model, []).append(row)

    return groups


def markdown_tables_by_model(rows):
    """Model마다 별도 Markdown table을 만든다."""
    sections = []

    for model, model_rows in group_rows_by_model(rows).items():
        headers = [
            "Run",
            *[b["display"] for b in BENCHMARKS],
            "Text Avg",
        ]

        lines = [
            f"### {model}",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] + ["---:" for _ in headers[1:]]) + " |",
        ]

        for row in model_rows:
            lines.append(
                "| "
                + " | ".join(str(row.get(h, "-")) for h in headers)
                + " |"
            )

        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def rich_table(rows):
    table = Table(
        title="Benchmark Results",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
        pad_edge=True,
    )

    table.add_column("Model", no_wrap=True)
    table.add_column("Run", style="bold", no_wrap=True)

    for benchmark in BENCHMARKS:
        table.add_column(
            benchmark["display"],
            justify="right",
        )

    table.add_column(
        "Text Avg",
        justify="right",
        style="bold",
    )

    # 각 Model별 Base* run을 기준으로 delta 계산
    base_rows_by_model = {
        model: find_base_row(model_rows)
        for model, model_rows in group_rows_by_model(rows).items()
    }

    def styled_value(value, base_value=None):
        if value == "-":
            return Text("-", style="dim")

        # incomplete marker
        incomplete = str(value).endswith("†")
        clean_value = str(value).rstrip("†")

        try:
            numeric = float(clean_value)
        except (TypeError, ValueError):
            return Text(str(value))

        text = Text(f"{numeric:.2f}")

        if base_value is not None:
            try:
                base_numeric = float(str(base_value).rstrip("†"))

                delta = numeric - base_numeric

                # Base 자체가 아닌 경우에만 delta 출력
                if abs(delta) > 1e-12:
                    if delta > 0:
                        text.append(f"  +{delta:.2f}", style="green")
                    else:
                        text.append(f"  {delta:.2f}", style="red")
            except (TypeError, ValueError):
                pass

        if incomplete:
            text.append(" †", style="yellow")

        return text

    columns = [
        *[b["display"] for b in BENCHMARKS],
        "Text Avg",
    ]

    for row in rows:
        values = []

        for column in columns:
            base_value = None

            base_row = base_rows_by_model.get(row.get("Model", "-"))

            if (
                base_row is not None
                and row is not base_row
            ):
                base_value = base_row.get(column)

            values.append(
                styled_value(
                    row.get(column, "-"),
                    base_value,
                )
            )

        run_text = Text(row["Run"])

        base_row = base_rows_by_model.get(row.get("Model", "-"))
        if base_row is row:
            run_text.stylize("bold cyan")

        table.add_row(
            Text(row["Model"]),
            run_text,
            *values,
        )

    console = Console()
    console.print()
    console.print(table)
    console.print()

    console.print(
        "[dim]Δ values are relative to the Base* run within each model. "
        "† indicates an incomplete run.[/dim]"
    )


def rich_tables_by_model(rows):
    """Model마다 별도의 Rich table을 출력한다."""
    console = Console()
    console.print()

    columns = [
        *[b["display"] for b in BENCHMARKS],
        "Text Avg",
    ]

    def styled_value(value, base_value=None):
        if value == "-":
            return Text("-", style="dim")

        incomplete = str(value).endswith("†")
        clean_value = str(value).rstrip("†")

        try:
            numeric = float(clean_value)
        except (TypeError, ValueError):
            return Text(str(value))

        text = Text(f"{numeric:.2f}")

        if base_value is not None:
            try:
                base_numeric = float(str(base_value).rstrip("†"))
                delta = numeric - base_numeric

                if abs(delta) > 1e-12:
                    if delta > 0:
                        text.append(f"  +{delta:.2f}", style="green")
                    else:
                        text.append(f"  {delta:.2f}", style="red")
            except (TypeError, ValueError):
                pass

        if incomplete:
            text.append(" †", style="yellow")

        return text

    for model, model_rows in group_rows_by_model(rows).items():
        table = Table(
            title=f"Benchmark Results — {model}",
            show_header=True,
            header_style="bold cyan",
            border_style="dim",
            pad_edge=True,
        )

        table.add_column("Run", style="bold", no_wrap=True)

        for benchmark in BENCHMARKS:
            table.add_column(
                benchmark["display"],
                justify="right",
            )

        table.add_column(
            "Text Avg",
            justify="right",
            style="bold",
        )

        # delta 기준은 동일 Model 내부의 Base* run.
        base_row = find_base_row(model_rows)

        for row in model_rows:
            values = []

            for column in columns:
                base_value = None

                if (
                    base_row is not None
                    and row is not base_row
                ):
                    base_value = base_row.get(column)

                values.append(
                    styled_value(
                        row.get(column, "-"),
                        base_value,
                    )
                )

            run_text = Text(row["Run"])

            if base_row is row:
                run_text.stylize("bold cyan")

            table.add_row(
                run_text,
                *values,
            )

        console.print(table)
        console.print()

    console.print(
        "[dim]Δ values are relative to the Base* run within each model. "
        "† indicates an incomplete run.[/dim]"
    )


def save_csv(rows, output_path):
    headers = [
        "Model",
        "Run",
        *[b["display"] for b in BENCHMARKS],
        "Text Avg",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def print_details(run_names, result_index=None):
    if result_index is None:
        result_index = discover_result_index()

    print("\nResult details:")

    for run_name in run_names:
        print(f"\n[{run_name}]")

        for benchmark in BENCHMARKS:
            result = read_result(benchmark, run_name, result_index)

            if result is None:
                print(f"  {benchmark['display']:<16} missing")
                continue

            print(
                f"  {benchmark['display']:<16} "
                f"metric={result['metric']:<20} "
                f"status={result['status']:<10} "
                f"score={result['score']}"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Show benchmark results by run name."
    )

    parser.add_argument(
        "runs",
        nargs="*",
        help=(
            "Run names to show. "
            "If omitted, all non-archive runs are discovered automatically."
        ),
    )

    parser.add_argument(
        "--decimals",
        type=int,
        default=2,
        help="Number of decimal places. Default: 2",
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional CSV output path.",
    )

    parser.add_argument(
        "--details",
        action="store_true",
        help="Show primary metric/status details.",
    )

    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print Markdown table instead of Rich terminal table.",
    )

    parser.add_argument(
        "--by-model",
        action="store_true",
        help="Print a separate benchmark table for each Model.",
    )

    args = parser.parse_args()

    result_index = discover_result_index()
    run_names = args.runs or discover_runs(result_index)

    if not run_names:
        raise SystemExit("No benchmark runs found.")

    rows = make_rows(run_names, args.decimals, result_index)

    if args.markdown:
        print()
        if args.by_model:
            print(markdown_tables_by_model(rows))
        else:
            print(markdown_table(rows))
        print()
    else:
        if args.by_model:
            rich_tables_by_model(rows)
        else:
            rich_table(rows)

    if args.csv:
        save_csv(rows, args.csv)
        print(f"CSV saved: {args.csv}")

    if args.details:
        print_details(run_names, result_index)


if __name__ == "__main__":
    main()
