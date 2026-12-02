#!/bin/bash

source .venv-text-eval/bin/activate

python scripts/show_benchmark_table.py --by-model
# python scripts/show_benchmark_table.py #--details
# python scripts/show_benchmark_table.py #--markdown
# python scripts/show_benchmark_table.py
