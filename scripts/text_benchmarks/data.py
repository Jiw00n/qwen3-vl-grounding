"""Pinned Hugging Face data, explicit label policy, and prompt construction."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "datasets" / "qwen3-vl-text-eval"


def configure_cache():
    """Keep all evaluator/dataset caches inside the project datasets symlink."""
    for key, subdir in {
        "HF_HOME": "hf",
        "HF_HUB_CACHE": "hub",
        "HF_DATASETS_CACHE": "arrow",
        "HF_XET_CACHE": "xet",
        "NLTK_DATA": "nltk",
    }.items():
        os.environ[key] = str(CACHE / subdir)
    CACHE.mkdir(parents=True, exist_ok=True)


def mc_prompt(question, options):
    return "Question: " + question + "\nOptions:\n" + "\n".join(
        f"{chr(65 + i)}. {option}" for i, option in enumerate(options)
    )


def row_mc(key, question, options, answer, category):
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Empty question: {key}")
    if not 2 <= len(options) <= 26:
        raise ValueError(f"Invalid choices for {key}: {len(options)}")
    valid_answers = [chr(65 + i) for i in range(len(options))]
    if answer not in valid_answers:
        raise ValueError(f"Invalid gold for {key}: {answer}")
    return dict(
        id=str(key), question=question, options=list(options), gold=answer, category=category
    )


def _norm_text(value):
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def corrected_choice_index(correct_answer, choices):
    """Resolve MMLU-Redux's string `correct_answer` to a choice index.

    Redux documents this column as a string. In practice it may be represented as
    a letter, a decorated letter, an index-like string, or the option text. We do
    not silently fall back to the original erroneous label if it cannot be resolved.
    """
    if correct_answer is None:
        raise ValueError("Missing corrected answer")

    raw = str(correct_answer).strip()
    if not raw:
        raise ValueError("Empty corrected answer")

    # A, (A), A., "answer: A", etc.
    letter_match = re.search(r"(?:^|\b|\()([A-Z])(?:\b|\)|\.|$)", raw.upper())
    if letter_match:
        idx = ord(letter_match.group(1)) - 65
        if 0 <= idx < len(choices):
            return idx

    # Exact/whitespace-normalized option text.
    normalized = _norm_text(raw)
    matches = [i for i, choice in enumerate(choices) if _norm_text(choice) == normalized]
    if len(matches) == 1:
        return matches[0]

    # Numeric strings are accepted last because option texts can themselves be numeric.
    if re.fullmatch(r"[+-]?\d+", raw):
        value = int(raw)
        if 0 <= value < len(choices):
            return value
        if 1 <= value <= len(choices):
            return value - 1

    raise ValueError(f"Cannot resolve corrected answer {correct_answer!r} against choices")


def load_items(config):
    configure_cache()
    from huggingface_hub import snapshot_download
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq

    source = config["dataset"]
    snapshot = Path(
        snapshot_download(
            source["repo"],
            repo_type="dataset",
            revision=source["revision"],
            allow_patterns=source["files"],
            cache_dir=str(CACHE / "hub"),
        )
    )
    kind = config["name"]
    items, excluded, examples = [], Counter(), defaultdict(list)

    def parquet_rows(pattern):
        paths = sorted(snapshot.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No files matched {pattern!r} in {snapshot}")
        return [row for path in paths for row in pq.read_table(path).to_pylist()]

    if kind == "mmlu-redux":
        paths = sorted(snapshot.glob("*/data-*.arrow"))
        if not paths:
            raise FileNotFoundError(f"No MMLU-Redux Arrow files found in {snapshot}")
        for path in paths:
            subject = path.parent.name
            for i, row in enumerate(ipc.open_stream(path).read_all().to_pylist()):
                error = row["error_type"]
                if error == "ok":
                    answer = int(row["answer"])

                elif error == "wrong_groundtruth":
                    corrected = row.get("correct_answer")

                    if corrected is None or not str(corrected).strip():
                        excluded["wrong_groundtruth_missing_correction"] += 1
                        continue

                    try:
                        answer = corrected_choice_index(corrected, row["choices"])
                    except ValueError:
                        excluded["wrong_groundtruth_unparseable_correction"] += 1
                        continue

                else:
                    excluded[error] += 1
                    continue
                if not 0 <= answer < len(row["choices"]):
                    raise ValueError(f"Out-of-range corrected gold: {subject}:{i}")
                items.append(
                    row_mc(
                        f"{subject}:{i}",
                        row["question"],
                        row["choices"],
                        chr(65 + answer),
                        subject,
                    )
                )

    elif kind == "mmlu-pro":
        for row in parquet_rows("data/validation-*.parquet"):
            examples[row["category"]].append(row)
        for row in parquet_rows("data/test-*.parquet"):
            original_options = list(row["options"])
            gold_text = original_options[row["answer_index"]]
            options = [o for o in original_options if o != "N/A"]
            if gold_text not in options:
                raise ValueError("MMLU-Pro gold removed during N/A cleanup")
            items.append(
                row_mc(
                    row["question_id"],
                    row["question"],
                    options,
                    chr(65 + options.index(gold_text)),
                    row["category"],
                )
            )

    elif kind in ("supergpqa", "ifeval"):
        paths = sorted(snapshot.glob("*.jsonl"))
        if not paths:
            raise FileNotFoundError(f"No JSONL files found in {snapshot}")
        for path in paths:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if kind == "ifeval":
                    items.append(
                        dict(
                            id=str(row["key"]),
                            prompt=row["prompt"],
                            gold=None,
                            category="instruction_following",
                            instruction=row,
                        )
                    )
                else:
                    item = row_mc(
                        row["uuid"],
                        row["question"],
                        row["options"],
                        row["answer_letter"],
                        row["discipline"],
                    )
                    item.update(field=row["field"], subfield=row["subfield"])
                    items.append(item)

    elif kind in ("aime-25", "hmmt-25"):
        for row in parquet_rows("data/train-*.parquet"):
            problem_type = row.get("problem_type") or []
            items.append(
                dict(
                    id=str(row["problem_idx"]),
                    question=row["problem"],
                    gold=str(row["answer"]),
                    category=" / ".join(problem_type) if problem_type else "math",
                )
            )
    else:
        raise ValueError(f"Unknown benchmark kind: {kind}")

    if not items or len({x["id"] for x in items}) != len(items):
        raise ValueError("No items or duplicate benchmark IDs")

    for item in items:
        if kind == "ifeval":
            # IFEval must receive the original prompt unchanged.
            messages = [{"role": "user", "content": item["prompt"]}]

        elif kind == "mmlu-pro":
            shots = examples[item["category"]][:5]
            if len(shots) != 5:
                raise ValueError(f'Expected 5 validation shots for {item["category"]}')
            system = (
                f'The following are multiple choice questions (with answers) about {item["category"]}. '
                'Think step by step and then output the answer in the format of '
                '"The answer is (X)" at the end.\n\n'
            )
            for shot in shots:
                options = [o for o in shot["options"] if o != "N/A"]
                cot = shot["cot_content"].removeprefix("A: ")
                system += mc_prompt(shot["question"], options) + "\nAnswer: " + cot + "\n\n"
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": mc_prompt(item["question"], item["options"])
                    + "\nAnswer: Let's think step by step.",
                },
            ]

        elif "options" in item:
            content = mc_prompt(item["question"], item["options"])
            content += (
                '\nThink step by step. End with "The answer is (X)", '
                "replacing X with the correct option letter."
            )
            messages = [{"role": "user", "content": content}]

        else:
            content = (
                item["question"]
                + "\nSolve the problem step by step. Put your final answer in \\boxed{...}."
            )
            messages = [{"role": "user", "content": content}]

        item["messages"] = messages

    metadata = dict(
        source=source,
        split=config["split"],
        eligible_items=len(items),
        excluded_by_reason=dict(excluded),
        prompt_protocol=config["protocol"],
    )
    return items, metadata
