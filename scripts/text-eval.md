# Qwen3-VL-4B-Instruct text benchmark runner

## 1. Install evaluator dependencies

```bash
python -m pip install -r scripts/requirements-text-eval.txt
```

Install vLLM separately in the serving environment if it is not already installed.

## 2. Start Qwen3-VL-4B-Instruct

```bash
TP_SIZE=1 bash scripts/serve_text_eval.sh
```

The defaults are `Qwen/Qwen3-VL-4B-Instruct`, port 8002, and `MAX_MODEL_LEN=65536`.
Adjust `TP_SIZE`, `MAX_MODEL_LEN`, and `GPU_MEMORY_UTILIZATION` through environment variables.

## 3. Smoke test one benchmark

```bash
python easy/ifeval/run.py --limit 5 --concurrency 2
```

`--limit` is only for smoke tests. A limited run is marked as not reference-comparable.

## 4. Full benchmark

```bash
python easy/ifeval/run.py
python easy/mmlu-redux/run.py
python hard/mmlu-pro/run.py
python hard/supergpqa/run.py
python extreme/aime-25/run.py
python extreme/hmmt-25/run.py
```

AIME-25 and HMMT-25 use their `config.json` default of 16 generations per problem.
All other benchmarks use one generation per item.

To run all six sequentially:

```bash
python scripts/run_all_text_benchmarks.py
```

## 5. Results

Every invocation creates a benchmark-local directory:

```text
<difficulty>/<benchmark>/results/<timestamp>__<model>/
├── generations.jsonl
├── metadata.json
├── summary.json
└── summary.md
```

Use `--run-name` to choose a stable directory name instead of the timestamp/model name:

```bash
python easy/ifeval/run.py --temperature 0 --run-name base-temp0
# easy/ifeval/results/base-temp0/
```

The chosen name is recorded as `run_name` in both `metadata.json` and `summary.json`.

`generations.jsonl` stores the raw model output and item-level score. `summary.json` and
`summary.md` contain aggregate performance. Prompts are not duplicated by default; use
`--save-prompts` when they are needed for auditing.

## 6. Resume an interrupted run

```bash
python hard/mmlu-pro/run.py --resume hard/mmlu-pro/results/<existing-run-directory>
```

Successful scored generations are reused. API failures are retried. A successful response
that was written before grading is re-graded without another inference request.

## 7. Qwen text generation defaults

The runner defaults to the Qwen3-VL model-card text settings:

```text
temperature=1.0
top_p=1.0
top_k=40
repetition_penalty=1.0
presence_penalty=2.0
max_tokens=32768
```

For AIME-25 and HMMT-25, omitting `--repeats` with `--temperature 0` automatically uses
one generation per item, since greedy decoding repeats the same output. Pass `--repeats`
explicitly if a different protocol is required.

`top_k` and `repetition_penalty` are sent as vLLM-specific fields via `extra_body`.
All settings can be overridden from the CLI, but overridden runs are marked as not
reference-comparable.
