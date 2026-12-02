#!/usr/bin/env python3
"""Run MMLU-Redux from this directory or any working directory."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from text_benchmarks.runner import main

if __name__ == "__main__":
    raise SystemExit(main(HERE))
