# MMMU-Pro benchmark

General VLM reasoning evaluation for the Qwen3-VL-4B-Instruct GUI-specialization preservation experiment.

## Dataset

- Official dataset: `MMMU/MMMU_Pro`
- Variant: `standard (10 options)`
- Split: `test`
- Expected examples: 1,730
- Only the required 10-option parquet files are downloaded (roughly 678 MB rather than the full ~2.99 GB repository).
- Local root: `<project>/datasets/mmmu-pro/`

The first preparation resolves `main` to an immutable Hugging Face commit and writes
`datasets/mmmu-pro/dataset_revision.json`. Later Base/step60/step213 runs reuse that pinned
revision. Use `--refresh-dataset-revision` only when intentionally changing the dataset revision.

## Why this setting

MMMU-Pro removes many text-only-answerable MMMU questions and expands the standard setting to
10 options. This makes it suitable for checking whether GUI specialization harms general visual
reasoning rather than only language ability.

The Qwen3-VL Technical Report (Table 4) reports 53.2 for Qwen3-VL-4B-Instruct on MMMU-Pro. The exact
benchmark-specific Qwen protocol is not fully published, and this project deliberately uses
temperature 0, so the local score should be used primarily for Base-vs-checkpoint comparison.

## Prepare/download only

```bash
# from the project root
source .venv-text-eval/bin/activate

python VLM-benchmark/mmmu-pro/run.py --prepare-only
```

## Dry run

Downloads/loads the dataset and validates prompt/image construction without contacting vLLM:

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --temperature 0 \
  --limit 3 \
  --run-name 4b-mmmu-pro-dryrun \
  --dry-run
```

## API smoke test

With the target vLLM server already running:

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --limit 3 \
  --concurrency 1 \
  --run-name 4b-mmmu-pro-smoke-temp0
```

## Full Base evaluation

```bash
python VLM-benchmark/mmmu-pro/run.py \
  --base-url http://127.0.0.1:8002/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct \
  --temperature 0 \
  --run-name 4b-base-temp0
```

The same command can be used for step60/step213 because the vLLM serving scripts expose the
common `Qwen/Qwen3-VL-4B-Instruct` alias. Change only `--run-name` after switching the server.

Result directories without the `4b-` prefix (for example `base-temp0`) hold the earlier 8B
experiment. Reusing a run name whose `metadata.json` records a different model or generation
setting stops with an error instead of mixing cached generations.

## Results

```text
VLM-benchmark/mmmu-pro/results/<run-name>/
├── generations.jsonl
├── metadata.json
├── summary.json
└── summary.md
```

`summary.json` follows the existing text benchmark convention: `metrics`, `primary_metric`,
`status`, `report_reference`, `generation`, and `run_name` are present so the shared result-table
script can consume it.

## Notes on determinism

- Evaluation generation should be run with `--temperature 0`.
- A missing/unparseable final option is scored wrong by default. This avoids the official MMMU
  parser's random-guess fallback, which would inject evaluation noise.
- `--official-random-fallback` is provided only for diagnostic compatibility. Its fallback is
  deterministically seeded per item rather than depending on process order.
- The prompt asks for chain-of-thought and an explicit final `Answer: LETTER` line.
