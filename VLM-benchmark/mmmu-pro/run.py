#!/usr/bin/env python3
"""MMMU-Pro standard-10 VLM benchmark against an OpenAI-compatible vLLM server."""

from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_ROOT = ROOT / "datasets" / "mmmu-pro"
SNAPSHOT_ROOT = DATA_ROOT / "hf_snapshot"
REVISION_PIN = DATA_ROOT / "dataset_revision.json"

MODEL = os.environ.get("QWEN_VLM_EVAL_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
BASE_URL = os.environ.get("QWEN_VLM_EVAL_BASE_URL", "http://127.0.0.1:8002/v1")
API_KEY = os.environ.get("QWEN_VLM_EVAL_API_KEY", "EMPTY")
CONCURRENCY = int(os.environ.get("QWEN_VLM_EVAL_CONCURRENCY", "4"))
REQUEST_TIMEOUT = float(os.environ.get("QWEN_VLM_EVAL_TIMEOUT", "1800"))
MAX_RETRIES = int(os.environ.get("QWEN_VLM_EVAL_MAX_RETRIES", "3"))

# Qwen's published Instruct-VLM defaults. This project intentionally overrides
# temperature to 0 at invocation time for deterministic preservation testing.
VLM_GENERATION = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
    "presence_penalty": 1.5,
    "max_tokens": 32768,
}

# Short independently worded CoT instruction preserving the benchmark's required
# answer format without depending on a model-specific chat template.
COT_INSTRUCTION = (
    "Think step by step. End with `Answer: LETTER`, where LETTER is one of the options."
)
DIRECT_INSTRUCTION = "Answer with only the option letter."

DOMAIN_SUBJECTS = {
    "Art and Design": {"Art", "Art_Theory", "Design", "Music"},
    "Business": {"Accounting", "Economics", "Finance", "Manage", "Marketing"},
    "Science": {"Biology", "Chemistry", "Geography", "Math", "Physics"},
    "Health and Medicine": {
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    },
    "Humanities and Social Science": {"History", "Literature", "Sociology", "Psychology"},
    "Tech and Engineering": {
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    },
}


def _json_dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _append_jsonl(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _normalize_base_url(value: str) -> str:
    value = value.rstrip("/")
    return value if value.endswith("/v1") else value + "/v1"


def _safe_run_name(value: str | None, model: str) -> str:
    if value is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
            raise ValueError(
                "--run-name must start with a letter/digit and contain only letters, "
                "digits, '.', '_' or '-'"
            )
        return value
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{timestamp}__{model.replace('/', '--')}"


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def _human_bytes(n: int) -> str:
    value = float(n)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{n} B"


def _resolve_revision(source: dict, refresh: bool = False) -> tuple[str, dict]:
    """Resolve mutable HF revision once, then pin it locally for all checkpoint runs."""
    requested = source.get("revision", "main")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    if requested == "main" and REVISION_PIN.exists() and not refresh:
        pin = json.loads(REVISION_PIN.read_text(encoding="utf-8"))
        if pin.get("repo") == source["repo"] and pin.get("resolved_revision"):
            return pin["resolved_revision"], pin

    from huggingface_hub import HfApi

    info = HfApi().dataset_info(source["repo"], revision=requested)
    resolved = info.sha
    pin = {
        "repo": source["repo"],
        "requested_revision": requested,
        "resolved_revision": resolved,
        "resolved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_dump(REVISION_PIN, pin)
    return resolved, pin


def _download_dataset(source: dict, refresh_revision: bool = False) -> tuple[Path, dict]:
    from huggingface_hub import snapshot_download

    resolved_revision, pin = _resolve_revision(source, refresh=refresh_revision)
    SNAPSHOT_ROOT.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=source["repo"],
        repo_type="dataset",
        revision=resolved_revision,
        allow_patterns=source["files"],
        local_dir=str(SNAPSHOT_ROOT),
    )

    parquet_dir = SNAPSHOT_ROOT / source["config"]
    parquet_files = sorted(parquet_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found under {parquet_dir}. Dataset download may be incomplete."
        )

    dataset_meta = {
        "repo": source["repo"],
        "requested_revision": source.get("revision", "main"),
        "resolved_revision": resolved_revision,
        "revision_pin_file": str(REVISION_PIN),
        "config": source["config"],
        "split": source["split"],
        "snapshot_root": str(SNAPSHOT_ROOT),
        "parquet_files": [str(p) for p in parquet_files],
        "downloaded_bytes": _dir_size(SNAPSHOT_ROOT),
        "downloaded_size": _human_bytes(_dir_size(SNAPSHOT_ROOT)),
        "pin": pin,
    }
    return parquet_dir, dataset_meta


def _parse_options(value) -> list[str]:
    if isinstance(value, list):
        options = value
    elif isinstance(value, tuple):
        options = list(value)
    elif isinstance(value, str):
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(f"options did not parse to a list: {value[:120]!r}")
        options = list(parsed)
    else:
        raise TypeError(f"Unsupported options value: {type(value).__name__}")

    if not 2 <= len(options) <= 26:
        raise ValueError(f"Unexpected option count: {len(options)}")
    return [str(x) for x in options]


def _image_bytes(cell) -> bytes | None:
    if cell is None:
        return None
    if isinstance(cell, (bytes, bytearray, memoryview)):
        return bytes(cell)
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if raw is not None:
            return bytes(raw)
        path = cell.get("path")
        if path:
            p = Path(path)
            if not p.is_absolute():
                p = SNAPSHOT_ROOT / p
            if p.exists():
                return p.read_bytes()
    # pyarrow may expose a struct-like object convertible to dict.
    try:
        as_dict = dict(cell)
    except Exception:
        as_dict = None
    if as_dict is not None and as_dict is not cell:
        return _image_bytes(as_dict)
    return None


def _detect_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    # Pillow/vLLM normally recognizes the common formats above. Keep a generic
    # binary fallback rather than silently altering image pixels.
    return "application/octet-stream"


def _data_url(data: bytes) -> str:
    return f"data:{_detect_mime(data)};base64,{base64.b64encode(data).decode('ascii')}"


def _subject_from_id(item_id: str) -> str | None:
    match = re.match(r"^(?:test|validation)_(.+?)_\d+$", str(item_id))
    return match.group(1) if match else None


def _domain_for_subject(subject: str | None) -> str | None:
    if subject is None:
        return None
    for domain, subjects in DOMAIN_SUBJECTS.items():
        if subject in subjects:
            return domain
    return None


def _construct_item(row: dict, prompt_mode: str) -> dict:
    options = _parse_options(row["options"])
    answer = str(row["answer"]).strip().upper()
    valid_letters = [chr(ord("A") + i) for i in range(len(options))]
    if answer not in valid_letters:
        raise ValueError(f"Invalid answer label {answer!r} for item {row.get('id')}")

    option_lines = "\n".join(f"{letter}. {opt}" for letter, opt in zip(valid_letters, options))
    instruction = COT_INSTRUCTION if prompt_mode == "cot" else DIRECT_INSTRUCTION
    raw_prompt = f"{row['question']}\n{option_lines}\n{instruction}"

    # MMMU-Pro standard questions/options may refer to images as <image N>.
    image_order = [int(x) for x in re.findall(r"<image\s+(\d+)>", raw_prompt)]
    prompt = re.sub(r"<image\s+\d+>", "[image]", raw_prompt)

    if not image_order:
        image_order = [
            i
            for i in range(1, 8)
            if _image_bytes(row.get(f"image_{i}")) is not None
        ]

    images: list[bytes] = []
    for idx in image_order:
        data = _image_bytes(row.get(f"image_{idx}"))
        if data is None:
            raise ValueError(f"Item {row.get('id')} references missing image_{idx}")
        images.append(data)

    if not images:
        raise ValueError(f"MMMU-Pro item {row.get('id')} contains no usable image")

    item_id = str(row["id"])
    subject = str(row.get("subject") or _subject_from_id(item_id) or "unknown")
    return {
        "id": item_id,
        "question": str(row["question"]),
        "options": options,
        "gold": answer,
        "subject": subject,
        "domain": _domain_for_subject(subject),
        "topic_difficulty": row.get("topic_difficulty"),
        "img_type": row.get("img_type") or row.get("image_type"),
        "prompt": prompt,
        "image_order": image_order,
        "images": images,
    }


def _load_items(parquet_dir: Path, config: dict) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    files = sorted(parquet_dir.glob("*.parquet"))
    items: list[dict] = []
    for path in files:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                items.append(_construct_item(row, config["prompt_mode"]))

    if not items:
        raise ValueError("No MMMU-Pro samples loaded")
    if len({x["id"] for x in items}) != len(items):
        raise ValueError("Duplicate MMMU-Pro IDs found")

    subjects = defaultdict(int)
    max_images = 0
    for item in items:
        subjects[item["subject"]] += 1
        max_images = max(max_images, len(item["images"]))

    metadata = {
        "eligible_items": len(items),
        "subject_counts": dict(sorted(subjects.items())),
        "max_images_per_prompt": max_images,
        "prompt_mode": config["prompt_mode"],
        "prompt_protocol": config["protocol"],
        "image_transport": "OpenAI chat content image_url with base64 data URLs; original image bytes preserved",
        "image_order_policy": "Follow <image N> references from question/options; fallback to numeric image column order",
    }
    return items, metadata


def _messages_for_item(item: dict) -> list[dict]:
    # Mirrors the official MMMU-Pro reference implementation's text-first message
    # construction while preserving the referenced image order.
    content = [{"type": "text", "text": item["prompt"]}]
    content.extend(
        {"type": "image_url", "image_url": {"url": _data_url(data)}}
        for data in item["images"]
    )
    return [{"role": "user", "content": content}]


def _extract_choice(response: str, options: list[str]) -> str | None:
    letters = [chr(ord("A") + i) for i in range(len(options))]
    if not isinstance(response, str):
        return None

    # Prefer the benchmark-requested final marker.
    answer_marks = list(re.finditer(r"(?i)answer\s*:\s*", response))
    if answer_marks:
        tail = response[answer_marks[-1].end() :]
        matches = re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", tail.upper())
        matches = [m for m in matches if m in letters]
        if matches:
            return matches[0]

    # Then explicit final-answer phrases.
    explicit = list(
        re.finditer(
            r"(?i)(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*\(?([A-Z])\)?",
            response,
        )
    )
    explicit = [m.group(1).upper() for m in explicit if m.group(1).upper() in letters]
    if explicit:
        return explicit[-1]

    # Official-style bracket/standalone-letter fallback: choose the last occurrence
    # so reasoning that mentions several candidates does not privilege the first one.
    candidates: list[tuple[int, str]] = []
    for letter in letters:
        for pat in [rf"\({letter}\)", rf"(?<![A-Za-z]){letter}\.(?![A-Za-z])", rf"(?<![A-Za-z]){letter}(?![A-Za-z])"]:
            for m in re.finditer(pat, response, re.I):
                candidates.append((m.start(), letter))
    if candidates:
        return max(candidates)[1]

    # Last-resort option-text matching, also used by the official evaluator.
    lowered = response.lower()
    text_matches = []
    for letter, option in zip(letters, options):
        option = option.strip()
        if len(option) >= 3 and option.lower() in lowered:
            text_matches.append(letter)
    if len(set(text_matches)) == 1:
        return text_matches[0]

    return None


def _deterministic_guess(item_id: str, choices: list[str], seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).digest()
    return choices[int.from_bytes(digest[:8], "big") % len(choices)]


def _score_item(item: dict, response: str, official_random_fallback: bool, parser_seed: int) -> dict:
    extracted = _extract_choice(response, item["options"])
    parse_failed = extracted is None
    used_fallback = False
    if extracted is None and official_random_fallback:
        choices = [chr(ord("A") + i) for i in range(len(item["options"]))]
        extracted = _deterministic_guess(item["id"], choices, parser_seed)
        used_fallback = True
    return {
        "correct": extracted == item["gold"],
        "extracted": extracted,
        "parse_failed": parse_failed,
        "official_random_fallback_used": used_fallback,
    }


def _read_latest(path: Path) -> dict[tuple[str, int], dict]:
    latest = {}
    if not path.exists():
        return latest
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            latest[(str(record["item_id"]), int(record["repeat"]))] = record
        except Exception as exc:
            raise ValueError(f"Malformed {path}:{lineno}: {exc}") from exc
    return latest


def _generation(args) -> dict:
    return {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "max_tokens": args.max_tokens,
    }


def _aggregate(config: dict, records: list[dict], expected: int) -> dict:
    successful = [r for r in records if r.get("status") == "ok" and "score" in r]
    pct = lambda xs: 100.0 * sum(xs) / len(xs) if xs else None

    accuracy = pct([r["score"]["correct"] for r in successful])
    by_subject_values: dict[str, list[bool]] = defaultdict(list)
    by_domain_values: dict[str, list[bool]] = defaultdict(list)
    for r in successful:
        by_subject_values[r.get("subject") or "unknown"].append(r["score"]["correct"])
        by_domain_values[r.get("domain") or "unknown"].append(r["score"]["correct"])

    by_subject = {
        k: {"n": len(v), "accuracy": pct(v)} for k, v in sorted(by_subject_values.items())
    }
    by_domain = {
        k: {"n": len(v), "accuracy": pct(v)} for k, v in sorted(by_domain_values.items())
    }
    complete = len(successful) == expected and not any(r.get("status") != "ok" for r in records)
    metrics = {
        "accuracy": accuracy,
        "macro_subject_accuracy": (
            sum(v["accuracy"] for v in by_subject.values()) / len(by_subject) if by_subject else None
        ),
        "macro_domain_accuracy": (
            sum(v["accuracy"] for v in by_domain.values()) / len(by_domain) if by_domain else None
        ),
    }
    return {
        "status": "complete" if complete else "incomplete",
        "expected_generations": expected,
        "scored_generations": len(successful),
        "api_errors": sum(r.get("status") == "api_error" for r in records),
        "grading_errors": sum("grading_error" in r for r in records),
        "truncated_generations": sum(r.get("finish_reason") == "length" for r in successful),
        "parse_failures": sum(r["score"].get("parse_failed", False) for r in successful),
        "official_random_fallbacks": sum(
            r["score"].get("official_random_fallback_used", False) for r in successful
        ),
        "metrics": metrics,
        "primary_metric": config["primary_metric"],
        "report_reference": config["report_score"],
        # Intentionally never claim exact comparability: the Qwen report does not
        # publish enough MMMU-Pro-specific protocol detail, and this project uses temp=0.
        "delta_from_report": None,
        "reference_comparable": False,
        "by_subject": by_subject,
        "by_domain": by_domain,
        "comparison_note": config["comparison_note"],
    }


def _summary_md(config: dict, summary: dict, metadata: dict) -> str:
    primary = summary["primary_metric"]
    value = summary["metrics"].get(primary)
    lines = [
        "# mmmu-pro result",
        "",
        f'- Status: `{summary["status"]}`',
        f'- Run name: `{metadata["run_name"]}`',
        f'- Model: `{metadata["model"]}`',
        f'- Items: `{metadata["selected_items"]}` / `{metadata["full_items"]}`',
        f'- Primary metric: `{primary}` = `{value}`',
        f'- Qwen report reference: `{summary["report_reference"]}`',
        f'- Reference comparable: `{summary["reference_comparable"]}`',
        f'- Parse failures: `{summary["parse_failures"]}`',
        f'- API errors: `{summary["api_errors"]}`',
        f'- Truncated generations: `{summary["truncated_generations"]}`',
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for k, v in summary["metrics"].items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Comparison note", "", config["comparison_note"], ""]
    return "\n".join(lines)


def _build_parser(config: dict) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run MMMU-Pro against an OpenAI-compatible vLLM server.")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--api-key", default=API_KEY)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--concurrency", type=int, default=CONCURRENCY)
    p.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT)
    p.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    p.add_argument("--run-name", default=None)
    p.add_argument("--limit", type=int, default=None, help="Smoke-test only; first N examples.")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--save-prompts", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--refresh-dataset-revision", action="store_true")
    p.add_argument("--revision", default=config["dataset"].get("revision", "main"))
    p.add_argument("--prompt-mode", choices=["cot", "direct"], default=config["prompt_mode"])
    p.add_argument("--official-random-fallback", action="store_true")
    p.add_argument("--parser-seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=VLM_GENERATION["temperature"])
    p.add_argument("--top-p", type=float, default=VLM_GENERATION["top_p"])
    p.add_argument("--top-k", type=int, default=VLM_GENERATION["top_k"])
    p.add_argument("--repetition-penalty", type=float, default=VLM_GENERATION["repetition_penalty"])
    p.add_argument("--presence-penalty", type=float, default=VLM_GENERATION["presence_penalty"])
    p.add_argument("--max-tokens", type=int, default=VLM_GENERATION["max_tokens"])
    return p


async def _run(config: dict, args) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.output is not None and args.resume is not None:
        raise ValueError("Use only one of --output or --resume")
    if args.run_name is not None and (args.output is not None or args.resume is not None):
        raise ValueError("--run-name cannot be combined with --output/--resume")

    # CLI revision/prompt overrides are copied into the run config before data loading.
    config = json.loads(json.dumps(config))
    config["dataset"]["revision"] = args.revision
    config["prompt_mode"] = args.prompt_mode
    config["protocol"] = (
        "MMMU-Pro standard 10-option test set; zero-shot multimodal "
        f"{args.prompt_mode.upper()} prompt; deterministic generation; official-style MCQ extraction"
    )

    parquet_dir, source_meta = _download_dataset(
        config["dataset"], refresh_revision=args.refresh_dataset_revision
    )
    items, dataset_meta = _load_items(parquet_dir, config)
    dataset_meta.update(source_meta)

    if len(items) != 1730:
        print(f"[WARN] Expected 1730 MMMU-Pro test items, loaded {len(items)}.")

    if args.prepare_only:
        print(json.dumps(dataset_meta, indent=2, ensure_ascii=False))
        return 0

    selected = items[: args.limit] if args.limit is not None else items
    run_name = _safe_run_name(args.run_name, args.model)
    result_dir = (
        args.resume.resolve()
        if args.resume is not None
        else (args.output.resolve() if args.output is not None else HERE / "results" / run_name)
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    records_path = result_dir / "generations.jsonl"
    metadata_path = result_dir / "metadata.json"

    generation = _generation(args)
    metadata = {
        "benchmark": config["name"],
        "difficulty": config["difficulty"],
        "run_name": run_name if args.resume is None else result_dir.name,
        "model": args.model,
        "base_url": _normalize_base_url(args.base_url),
        "dataset": dataset_meta,
        "config": config,
        "full_items": len(items),
        "selected_items": len(selected),
        "repeats": 1,
        "expected_generations": len(selected),
        "generation": generation,
        "concurrency": args.concurrency,
        "prompt_mode": args.prompt_mode,
        "scoring_protocol": (
            "official-style MMMU-Pro MCQ extraction; parse failure is wrong"
            if not args.official_random_fallback
            else "official-style extraction with deterministic per-item random-choice fallback"
        ),
        "official_random_fallback": args.official_random_fallback,
        "parser_seed": args.parser_seed,
        "image_preprocessing": (
            "No client-side resize/crop/re-encode. Original HF image bytes are sent as data URLs; "
            "the served Qwen3-VL/vLLM processor controls model-side preprocessing."
        ),
        "reference_comparable": False,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # A reused --run-name must not pick up cached generations from a different
    # model or setting (e.g. old 8B results under the same name).
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        compatibility_keys = ["benchmark", "model", "generation", "selected_items", "prompt_mode"]
        mismatches = [key for key in compatibility_keys if old.get(key) != metadata.get(key)]
        if mismatches:
            raise ValueError(
                f"Existing metadata mismatch in {result_dir}: {', '.join(mismatches)}. "
                "Use a new --run-name/--output for a different model or setting."
            )
    _json_dump(metadata_path, metadata)

    if args.dry_run:
        preview = [
            {
                "id": x["id"],
                "subject": x["subject"],
                "gold": x["gold"],
                "option_count": len(x["options"]),
                "image_count": len(x["images"]),
                "image_order": x["image_order"],
                "prompt_preview": x["prompt"][:500],
            }
            for x in selected[:3]
        ]
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        print(json.dumps({"preview": preview}, indent=2, ensure_ascii=False))
        print(f"Dry run OK: {len(selected)} selected items")
        return 0

    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        base_url=metadata["base_url"], api_key=args.api_key, timeout=args.timeout, max_retries=0
    )
    models = await client.models.list()
    served = [m.id for m in models.data]
    if args.model not in served:
        raise RuntimeError(f"Requested model {args.model!r} not served. Available: {served}")

    latest = _read_latest(records_path)
    item_by_id = {x["id"]: x for x in selected}

    # Re-grade cached successful responses when necessary.
    for key, record in list(latest.items()):
        if record.get("status") == "ok" and "score" not in record:
            item = item_by_id.get(key[0])
            if item is not None:
                record["score"] = _score_item(
                    item, record.get("response", ""), args.official_random_fallback, args.parser_seed
                )
                _append_jsonl(records_path, record)
                latest[key] = record

    pending = []
    for item in selected:
        key = (item["id"], 0)
        prev = latest.get(key)
        if prev and prev.get("status") == "ok" and "score" in prev:
            continue
        pending.append(item)

    print(
        f"[mmmu-pro] items={len(selected)} cached={len(selected)-len(pending)} "
        f"pending={len(pending)} max_images={dataset_meta['max_images_per_prompt']}"
    )
    sem = asyncio.Semaphore(args.concurrency)

    async def infer_one(item: dict) -> dict:
        base = {
            "benchmark": "mmmu-pro",
            "item_id": item["id"],
            "repeat": 0,
            "subject": item["subject"],
            "domain": item["domain"],
            "gold": item["gold"],
            "option_count": len(item["options"]),
            "image_count": len(item["images"]),
            "image_order": item["image_order"],
        }
        last_error = None
        for attempt in range(args.max_retries + 1):
            try:
                async with sem:
                    start = time.perf_counter()
                    completion = await client.chat.completions.create(
                        model=args.model,
                        messages=_messages_for_item(item),
                        temperature=args.temperature,
                        top_p=args.top_p,
                        presence_penalty=args.presence_penalty,
                        max_tokens=args.max_tokens,
                        extra_body={
                            "top_k": args.top_k,
                            "repetition_penalty": args.repetition_penalty,
                        },
                    )
                    latency = time.perf_counter() - start
                choice = completion.choices[0]
                response = choice.message.content or ""
                if not isinstance(response, str):
                    response = str(response)
                record = {
                    **base,
                    "status": "ok",
                    "response": response,
                    "finish_reason": choice.finish_reason,
                    "latency_seconds": latency,
                    "request_attempt": attempt + 1,
                    "usage": completion.usage.model_dump() if completion.usage else None,
                }
                if args.save_prompts:
                    record["prompt"] = item["prompt"]
                record["score"] = _score_item(
                    item, response, args.official_random_fallback, args.parser_seed
                )
                return record
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < args.max_retries:
                    await asyncio.sleep(min(30.0, (2**attempt) + random.random()))
        return {
            **base,
            "status": "api_error",
            "error": last_error,
            "request_attempt": args.max_retries + 1,
        }

    completed = len(selected) - len(pending)
    if pending:
        tasks = [asyncio.create_task(infer_one(item)) for item in pending]
        for future in asyncio.as_completed(tasks):
            record = await future
            _append_jsonl(records_path, record)
            latest[(record["item_id"], 0)] = record
            completed += 1
            if completed % 10 == 0 or completed == len(selected):
                print(f"[mmmu-pro] {completed}/{len(selected)}")

    ordered = [latest[(item["id"], 0)] for item in selected if (item["id"], 0) in latest]
    summary = _aggregate(config, ordered, len(selected))
    summary.update(
        {
            "result_dir": str(result_dir),
            "generation": generation,
            "full_items": len(items),
            "selected_items": len(selected),
            "repeats": 1,
            "run_name": metadata["run_name"],
        }
    )
    _json_dump(result_dir / "summary.json", summary)
    (result_dir / "summary.md").write_text(_summary_md(config, summary, metadata), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Results: {result_dir}")
    return 0 if summary["status"] == "complete" else 2


def main() -> int:
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    args = _build_parser(config).parse_args()
    return asyncio.run(_run(config, args))


if __name__ == "__main__":
    raise SystemExit(main())
