"""End-to-end runner for one benchmark directory."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from text_eval_defaults import (
    API_KEY,
    BASE_URL,
    CONCURRENCY,
    MAX_RETRIES,
    MODEL,
    REQUEST_TIMEOUT,
    TEXT_GENERATION,
)
from .data import load_items
from .scoring import aggregate, prepare_ifeval, score_one


def _json_dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_latest_records(path: Path):
    latest = {}
    if not path.exists():
        return latest
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            key = (str(record["item_id"]), int(record["repeat"]))
        except Exception as exc:
            raise ValueError(f"Malformed {path}:{line_number}: {exc}") from exc
        latest[key] = record
    return latest


def _normalize_base_url(value: str) -> str:
    value = value.rstrip("/")
    return value if value.endswith("/v1") else value + "/v1"


def _seed_for(base_seed, item_id, repeat):
    if base_seed is None:
        return None
    digest = hashlib.sha256(f"{item_id}:{repeat}".encode()).digest()
    offset = int.from_bytes(digest[:4], "big")
    return (int(base_seed) + offset) % (2**31 - 1)


def _message_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                pieces.append(str(part.get("text", "")))
            else:
                pieces.append(str(part))
        return "\n".join(pieces)
    return str(content)


def _record_base(config, item, repeat):
    record = {
        "benchmark": config["name"],
        "item_id": item["id"],
        "repeat": repeat,
        "category": item.get("category"),
        "gold": item.get("gold"),
    }
    for key in ("field", "subfield"):
        if item.get(key) is not None:
            record[key] = item[key]
    return record


def _build_parser(config):
    parser = argparse.ArgumentParser(
        description=f'Run {config["name"]} against an OpenAI-compatible vLLM server.'
    )
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--api-key", default=API_KEY)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Stable result directory name under <benchmark>/results/ (instead of timestamp/model).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only; first N items.")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic sampling seed.")
    parser.add_argument("--output", type=Path, default=None, help="New result directory.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume an existing result directory; failed generations are retried.",
    )
    parser.add_argument("--save-prompts", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Load/validate data without inference.")

    parser.add_argument("--temperature", type=float, default=TEXT_GENERATION["temperature"])
    parser.add_argument("--top-p", type=float, default=TEXT_GENERATION["top_p"])
    parser.add_argument("--top-k", type=int, default=TEXT_GENERATION["top_k"])
    parser.add_argument(
        "--repetition-penalty", type=float, default=TEXT_GENERATION["repetition_penalty"]
    )
    parser.add_argument(
        "--presence-penalty", type=float, default=TEXT_GENERATION["presence_penalty"]
    )
    parser.add_argument("--max-tokens", type=int, default=TEXT_GENERATION["max_tokens"])
    return parser


def _generation_from_args(args):
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "max_tokens": args.max_tokens,
    }


def _completion_kwargs(args, item, seed=None):
    """Build the exact OpenAI-compatible request payload used for inference."""
    kwargs = dict(
        model=args.model,
        messages=item["messages"],
        temperature=args.temperature,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        max_tokens=args.max_tokens,
        extra_body={
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
        },
    )
    if seed is not None:
        kwargs["seed"] = seed
    return kwargs


def _default_output_dir(benchmark_dir, model, run_name=None):
    if run_name is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
            raise ValueError(
                "--run-name must contain only letters, digits, '.', '_' or '-' and start with a letter/digit"
            )
        return benchmark_dir / "results" / run_name
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_model = model.replace("/", "--")
    return benchmark_dir / "results" / f"{timestamp}__{safe_model}"


def _summary_markdown(config, summary, metadata):
    primary = summary["primary_metric"]
    primary_value = summary["metrics"].get(primary)
    lines = [
        f'# {config["name"]} result',
        "",
        f'- Status: `{summary["status"]}`',
        f'- Run name: `{metadata["run_name"]}`',
        f'- Model: `{metadata["model"]}`',
        f'- Items: `{metadata["selected_items"]}` / `{metadata["full_items"]}`',
        f'- Repeats: `{metadata["repeats"]}`',
        f'- Primary metric: `{primary}` = `{primary_value}`',
        f'- Report reference: `{summary["report_reference"]}`',
        f'- Delta from report: `{summary["delta_from_report"]}`',
        f'- API errors: `{summary["api_errors"]}`',
        f'- Grading errors: `{summary["grading_errors"]}`',
        f'- Parse failures: `{summary["parse_failures"]}`',
        f'- Truncated generations: `{summary["truncated_generations"]}`',
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, value in summary["metrics"].items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Comparison note", "", config["comparison_note"], ""]
    return "\n".join(lines)


async def _run_async(benchmark_dir: Path, config, items, dataset_metadata, args):
    if args.output is not None and args.run_name is not None:
        raise ValueError("Use only one of --output or --run-name")
    if args.resume is not None and args.run_name is not None:
        raise ValueError("Use only one of --resume or --run-name")

    repeats = args.repeats
    if repeats is None and args.temperature == 0 and config["name"] in {"aime-25", "hmmt-25"}:
        repeats = 1
    if repeats is None:
        repeats = config["default_repeats"]

    if args.concurrency < 1 or repeats < 1:
        raise ValueError("--concurrency and --repeats must be >= 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.output is not None and args.resume is not None:
        raise ValueError("Use only one of --output or --resume")

    full_items = len(items)
    selected = items[: args.limit] if args.limit is not None else items
    expected = len(selected) * repeats
    generation = _generation_from_args(args)
    official_generation = generation == TEXT_GENERATION
    reference_comparable = (
        len(selected) == full_items
        and repeats == config["default_repeats"]
        and official_generation
    )

    result_dir = (
        args.resume.resolve()
        if args.resume is not None
        else (
            args.output.resolve()
            if args.output is not None
            else _default_output_dir(benchmark_dir, args.model, args.run_name)
        )
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    records_path = result_dir / "generations.jsonl"
    metadata_path = result_dir / "metadata.json"

    metadata = {
        "benchmark": config["name"],
        "difficulty": config["difficulty"],
        "run_name": args.run_name or result_dir.name,
        "model": args.model,
        "base_url": _normalize_base_url(args.base_url),
        "dataset": dataset_metadata,
        "config": config,
        "full_items": full_items,
        "selected_items": len(selected),
        "repeats": repeats,
        "expected_generations": expected,
        "generation": generation,
        "concurrency": args.concurrency,
        "seed": args.seed,
        "reference_comparable": reference_comparable,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    # Also checked without --resume: a reused --run-name must not pick up cached
    # generations from a different model (e.g. old 8B results under the same name).
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        compatibility_keys = ["benchmark", "model", "generation", "repeats", "selected_items"]
        mismatches = [key for key in compatibility_keys if old.get(key) != metadata.get(key)]
        if mismatches:
            raise ValueError(
                f"Existing metadata mismatch in {result_dir}: {', '.join(mismatches)}. "
                "Use a new --run-name/--output for a different model or setting."
            )
        if args.resume is not None:
            # Preserve original start time while recording resume time.
            metadata["started_at_utc"] = old.get("started_at_utc", metadata["started_at_utc"])
            metadata["resumed_at_utc"] = datetime.now(timezone.utc).isoformat()

    _json_dump(metadata_path, metadata)

    if args.dry_run:
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        print(f"Dry run OK: {len(selected)} items, {expected} generations")
        return 0

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=metadata["base_url"],
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=0,
    )

    # Fail early on a wrong endpoint/model name.
    models = await client.models.list()
    served = [model.id for model in models.data]
    if args.model not in served:
        raise RuntimeError(
            f"Requested model {args.model!r} is not served by {metadata['base_url']}. "
            f"Available models: {served}"
        )

    ifeval = None
    evaluator_metadata = None
    if config["name"] == "ifeval":
        ifeval, evaluator_metadata = prepare_ifeval()
        metadata["ifeval_evaluator"] = evaluator_metadata
        _json_dump(metadata_path, metadata)

    latest = _read_latest_records(records_path)

    # Re-grade successful cached responses if a previous run ended between inference and grading.
    for key, record in list(latest.items()):
        if record.get("status") == "ok" and "score" not in record and record.get("response") is not None:
            item_id, _ = key
            item = next((x for x in selected if str(x["id"]) == item_id), None)
            if item is not None:
                try:
                    record["score"] = score_one(config, item, record["response"], ifeval=ifeval)
                    record.pop("grading_error", None)
                    _append_jsonl(records_path, record)
                    latest[key] = record
                except Exception as exc:
                    record["grading_error"] = f"{type(exc).__name__}: {exc}"
                    _append_jsonl(records_path, record)
                    latest[key] = record

    pending = []
    for item in selected:
        for repeat in range(repeats):
            key = (str(item["id"]), repeat)
            previous = latest.get(key)
            if previous and previous.get("status") == "ok" and "score" in previous:
                continue
            pending.append((item, repeat))

    print(
        f'[{config["name"]}] items={len(selected)} repeats={repeats} '
        f"expected={expected} cached={expected - len(pending)} pending={len(pending)}"
    )

    semaphore = asyncio.Semaphore(args.concurrency)

    async def infer_one(item, repeat):
        base = _record_base(config, item, repeat)
        seed = _seed_for(args.seed, item["id"], repeat)
        last_error = None

        for attempt in range(args.max_retries + 1):
            try:
                async with semaphore:
                    start = time.perf_counter()
                    kwargs = _completion_kwargs(args, item, seed)
                    completion = await client.chat.completions.create(**kwargs)
                    latency = time.perf_counter() - start

                choice = completion.choices[0]
                response = _message_text(choice.message.content)
                record = dict(
                    base,
                    status="ok",
                    response=response,
                    finish_reason=choice.finish_reason,
                    latency_seconds=latency,
                    request_attempt=attempt + 1,
                    seed=seed,
                    usage=(completion.usage.model_dump() if completion.usage else None),
                )
                if args.save_prompts:
                    record["messages"] = item["messages"]
                try:
                    record["score"] = score_one(config, item, response, ifeval=ifeval)
                except Exception as exc:
                    record["grading_error"] = f"{type(exc).__name__}: {exc}"
                return record

            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < args.max_retries:
                    await asyncio.sleep(min(30.0, (2**attempt) + random.random()))

        return dict(
            base,
            status="api_error",
            error=last_error,
            request_attempt=args.max_retries + 1,
            seed=seed,
        )

    completed = expected - len(pending)
    if pending:
        tasks = [asyncio.create_task(infer_one(item, repeat)) for item, repeat in pending]
        for future in asyncio.as_completed(tasks):
            record = await future
            _append_jsonl(records_path, record)
            latest[(str(record["item_id"]), int(record["repeat"]))] = record
            completed += 1
            if completed % 10 == 0 or completed == expected:
                print(f'[{config["name"]}] {completed}/{expected}')

    ordered = []
    for item in selected:
        for repeat in range(repeats):
            key = (str(item["id"]), repeat)
            if key in latest:
                ordered.append(latest[key])

    summary = aggregate(
        config,
        ordered,
        expected,
        reference_comparable=reference_comparable,
    )
    summary["result_dir"] = str(result_dir)
    summary["generation"] = generation
    summary["full_items"] = full_items
    summary["selected_items"] = len(selected)
    summary["repeats"] = repeats
    summary["run_name"] = metadata["run_name"]

    _json_dump(result_dir / "summary.json", summary)
    (result_dir / "summary.md").write_text(
        _summary_markdown(config, summary, metadata), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results: {result_dir}")
    return 0 if summary["status"] == "complete" else 2


def main(benchmark_dir):
    benchmark_dir = Path(benchmark_dir).resolve()
    config_path = benchmark_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    args = _build_parser(config).parse_args()
    items, dataset_metadata = load_items(config)
    return asyncio.run(_run_async(benchmark_dir, config, items, dataset_metadata, args))
