#!/usr/bin/env python3
"""Run all six text benchmarks sequentially; each benchmark owns its result directory."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = [
    ROOT / "easy" / "ifeval",
    ROOT / "easy" / "mmlu-redux",
    ROOT / "hard" / "mmlu-pro",
    ROOT / "hard" / "supergpqa",
    ROOT / "extreme" / "aime-25",
    ROOT / "extreme" / "hmmt-25",
]


def main():
    failures = []
    for benchmark in BENCHMARKS:
        print(f"\n===== {benchmark.relative_to(ROOT)} =====", flush=True)
        command = [sys.executable, str(benchmark / "run.py"), *sys.argv[1:]]
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode != 0:
            failures.append((benchmark.name, completed.returncode))
    if failures:
        print("Failures:", failures, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
