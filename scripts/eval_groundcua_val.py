#!/usr/bin/env python3
"""Evaluate a Qwen3-VL checkpoint on the fixed GroundCUA validation parquet via vLLM."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import mimetypes
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

PROMPT_TEMPLATE = """You are a GUI grounding assistant.

Given the screenshot and the user's instruction, identify the UI element that should be clicked.

The screen coordinate system is normalized to 1000 x 1000:
- x ranges from 0 to 1000 from left to right.
- y ranges from 0 to 1000 from top to bottom.

Return exactly one tool call in the following format:

<tool_call>
{{"name":"computer_use","arguments":{{"action":"left_click","coordinate":[x,y]}}}}
</tool_call>

The coordinate should be near the center of the target UI element.

User instruction:
{problem}"""

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    p.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--run-name", required=True)
    p.add_argument("--benchmark", default="GroundCUA-val", help="Benchmark name to record in results.")
    p.add_argument("--output-root", type=Path, default=Path("results/groundcua"))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def image_path(value):
    if isinstance(value, str):
        return Path(value)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return Path(value[0])
    raise ValueError(f"unsupported image field: {type(value)}")


def parse_truth(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("answer is not dict")
    bbox = value.get("bbox")
    if bbox is None and value.get("center") is not None:
        x, y = map(float, value["center"])
        bbox = [x, y, x, y]
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("missing bbox")
    return [float(v) for v in bbox]


def extract_coordinate(response):
    m = TOOL_CALL_PATTERN.search((response or "").strip())
    if m is None:
        return None
    try:
        call = json.loads(m.group(1))
        if call["name"] != "computer_use":
            return None
        args = call["arguments"]
        if args["action"] != "left_click":
            return None
        x, y = map(float, args["coordinate"])
        if not (0 <= x <= 1000 and 0 <= y <= 1000):
            return None
        return x, y
    except Exception:
        return None


def score(response, bbox):
    c = extract_coordinate(response)
    if c is None:
        return {"accuracy": 0.0, "format": 0.0, "proximity": 0.0, "overall": 0.0}
    x, y = c
    x1, y1, x2, y2 = bbox
    if x1 <= x <= x2 and y1 <= y <= y2:
        return {"accuracy": 1.0, "format": 1.0, "proximity": 1.0, "overall": 1.0}
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    dist = math.hypot(dx, dy)
    proximity = math.exp(-8.0 * dist / math.sqrt(1000.0**2 + 1000.0**2))
    return {"accuracy": 0.0, "format": 1.0, "proximity": proximity, "overall": 0.5 * proximity}


def data_url(path: Path):
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def request_one(base_url, model, temperature, max_tokens, timeout, problem, img):
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url(img)}},
                {"type": "text", "text": PROMPT_TEMPLATE.format(problem=problem)},
            ],
        }],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    return payload["choices"][0]["message"]["content"] or ""


def main():
    args = parse_args()
    out = args.output_root / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    generations_path = out / "generations.jsonl"
    summary_path = out / "summary.json"
    metadata_path = out / "metadata.json"

    table = pq.read_table(args.parquet)
    rows = table.to_pylist()
    if args.limit is not None:
        rows = rows[:args.limit]

    image_col = next((x for x in ("images", "image", "image_path") if x in table.column_names), None)
    if image_col is None:
        raise SystemExit(f"No image column in {table.column_names}")

    metadata = {
        "benchmark": args.benchmark,
        "run_name": args.run_name,
        "model": args.model,
        "parquet": str(args.parquet),
        "num_samples": len(rows),
        "generation": {"temperature": args.temperature, "max_tokens": args.max_tokens},
        "concurrency": args.concurrency,
        "base_url": args.base_url,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    started = time.time()

    def work(pair):
        idx, row = pair
        problem = str(row["problem"]).strip()
        img = image_path(row[image_col])
        bbox = parse_truth(row["answer"])
        try:
            response = request_one(
                args.base_url, args.model, args.temperature, args.max_tokens,
                args.timeout, problem, img,
            )
            err = None
        except Exception as e:
            response = ""
            err = f"{type(e).__name__}: {e}"
        metrics = score(response, bbox)
        return {
            "index": idx,
            "id": row.get("id"),
            "problem": problem,
            "image": str(img),
            "bbox": bbox,
            "response": response,
            "error": err,
            **metrics,
        }

    results = [None] * len(rows)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(work, item): item[0] for item in enumerate(rows)}
        for fut in concurrent.futures.as_completed(futures):
            item = fut.result()
            results[item["index"]] = item
            completed += 1
            if completed % 100 == 0 or completed == len(rows):
                print(f"[{args.benchmark}] {completed}/{len(rows)}", flush=True)

    with generations_path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    n = len(results) or 1
    errors = sum(bool(x["error"]) for x in results)
    parse_failures = sum(x["format"] == 0.0 for x in results)
    metrics = {
        "accuracy": 100.0 * sum(x["accuracy"] for x in results) / n,
        "format_rate": 100.0 * sum(x["format"] for x in results) / n,
        "mean_proximity": 100.0 * sum(x["proximity"] for x in results) / n,
        "mean_overall": 100.0 * sum(x["overall"] for x in results) / n,
    }
    summary = {
        "status": "complete",
        "benchmark": args.benchmark,
        "run_name": args.run_name,
        "model": args.model,
        "num_samples": len(results),
        "request_errors": errors,
        "parse_failures": parse_failures,
        "metrics": metrics,
        "primary_metric": "accuracy",
        "elapsed_seconds": time.time() - started,
        "generation": metadata["generation"],
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
