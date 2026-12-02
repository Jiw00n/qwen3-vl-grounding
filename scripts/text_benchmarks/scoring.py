"""Official IFEval checks and final-answer scoring."""

import hashlib
import random
import re
import sys
from collections import defaultdict

from .data import CACHE

IFEVAL_COMMIT = "c27ed001a50cf23f8db4d8ab4c537a36a72982de"


def prepare_ifeval():
    import httpx
    import nltk
    from langdetect import DetectorFactory

    destination = CACHE / "evaluators" / IFEVAL_COMMIT
    package = destination / "instruction_following_eval"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").touch()
    hashes = {}
    for name in [
        "evaluation_lib.py",
        "instructions.py",
        "instructions_registry.py",
        "instructions_util.py",
        "LICENSE",
    ]:
        target = destination / name if name == "LICENSE" else package / name
        if not target.exists():
            prefix = "" if name == "LICENSE" else "instruction_following_eval/"
            url = (
                "https://raw.githubusercontent.com/google-research/google-research/"
                f"{IFEVAL_COMMIT}/{prefix}{name}"
            )
            response = httpx.get(url, follow_redirects=True, timeout=60)
            response.raise_for_status()
            temporary = target.with_suffix(target.suffix + ".download")
            temporary.write_bytes(response.content)
            temporary.replace(target)
        hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()

    nltk_path = str(CACHE / "nltk")
    nltk.data.path.insert(0, nltk_path)
    for resource in ["punkt", "punkt_tab"]:
        if not nltk.download(resource, download_dir=nltk_path, quiet=True):
            raise RuntimeError(f"NLTK resource download failed: {resource}")

    DetectorFactory.seed = 0
    if str(destination) not in sys.path:
        sys.path.insert(0, str(destination))
    from instruction_following_eval import evaluation_lib

    return evaluation_lib, {"commit": IFEVAL_COMMIT, "sha256": hashes}


def last_boxed(text):
    """Extract the last balanced boxed expression, including nested fractions."""
    starts = list(re.finditer(r"\\boxed\s*\{", text))
    if not starts:
        return None
    start = starts[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
    return None


def choice_answer(text, options, upstream_fallback=False):
    """Extract an MCQ letter, preferring explicit final-answer phrases."""
    clean = text.replace("**", "")
    boxed = last_boxed(clean)
    candidates = []
    if boxed and re.fullmatch(r"[A-Z]", boxed.strip(), re.I):
        candidates.append((clean.rfind("\\boxed"), boxed.strip().upper()))

    patterns = [
        r"(?i:final\s+answer|the\s+answer|answer)\s*(?i:is|:)\s*\(?([A-Z])\)?(?![A-Za-z])",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, clean):
            candidates.append((match.start(), match.group(1).upper()))

    candidate = max(candidates)[1] if candidates else None
    if candidate is None and re.fullmatch(r"\s*\(?[A-Z]\)?[.\s]*", clean, re.I):
        candidate = re.search(r"[A-Z]", clean, re.I).group().upper()

    # Upstream MMLU-Pro evaluators use a final lone-letter fallback.
    if candidate is None and upstream_fallback:
        allowed = "".join(chr(65 + i) for i in range(len(options)))
        matches = list(re.finditer(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", clean, re.I))
        if matches:
            candidate = matches[-1].group(1).upper()

    valid = [chr(65 + i) for i in range(len(options))]
    return candidate if candidate in valid else None


def score_one(config, item, response, ifeval=None):
    if config["name"] == "ifeval":
        random.seed(0)
        raw = item["instruction"]
        inp = ifeval.InputExample(
            **{k: raw[k] for k in ("key", "instruction_id_list", "prompt", "kwargs")}
        )
        result = {}
        for mode in ("strict", "loose"):
            output = getattr(ifeval, f"test_instruction_following_{mode}")(
                inp, {inp.prompt: response}
            )
            result["prompt_" + mode] = output.follow_all_instructions
            result["instruction_" + mode] = output.follow_instruction_list
        return dict(
            correct=result["prompt_strict"], extracted=None, parse_failed=False, **result
        )

    if "options" in item:
        answer = choice_answer(
            response,
            item["options"],
            upstream_fallback=config["name"] == "mmlu-pro",
        )
        return dict(
            correct=answer == item["gold"],
            extracted=answer,
            parse_failed=answer is None,
        )

    answer = last_boxed(response)
    if answer is None:
        matches = re.findall(
            r"(?:final answer|answer)\s*(?:is|:)\s*([^\n]+)", response, re.I
        )
        answer = matches[-1].strip().rstrip(".") if matches else None
    if answer is None:
        return dict(correct=False, extracted=None, parse_failed=True)

    if config["name"] == "aime-25":
        clean = answer.strip().strip("$").strip()
        valid = bool(re.fullmatch(r"\d{1,3}", clean))
        return dict(
            correct=valid and int(clean) == int(item["gold"]),
            extracted=answer,
            parse_failed=not valid,
        )

    from math_verify import LatexExtractionConfig, parse, verify

    gold = parse(
        "\\boxed{" + item["gold"] + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
    )
    if not gold:
        raise ValueError(
            f'Cannot parse HMMT reference answer for {item["id"]}: {item["gold"]}'
        )
    prediction = parse(
        "\\boxed{" + answer + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
    )
    return dict(
        correct=bool(prediction) and bool(verify(gold, prediction)),
        extracted=answer,
        parse_failed=not bool(prediction),
    )


def aggregate(config, records, expected, reference_comparable=True):
    successful = [r for r in records if r.get("status") == "ok"]
    scored = [r for r in successful if "score" in r]
    by_category, by_repeat, by_field, by_subfield = (
        defaultdict(list) for _ in range(4)
    )
    for record in scored:
        correct = record["score"]["correct"]
        by_category[record["category"]].append(correct)
        by_repeat[str(record["repeat"])].append(correct)
        if record.get("field"):
            by_field[record["field"]].append(correct)
        if record.get("subfield"):
            by_subfield[
                (record["category"], record["field"], record["subfield"])
            ].append(correct)

    pct = lambda xs: 100 * sum(xs) / len(xs) if xs else None
    accuracy = pct([r["score"]["correct"] for r in scored])
    metrics = {"accuracy": accuracy}
    category_scores = {
        key: {"n": len(values), "accuracy": pct(values)}
        for key, values in sorted(by_category.items())
    }
    metrics["macro_category_accuracy"] = (
        sum(v["accuracy"] for v in category_scores.values()) / len(category_scores)
        if category_scores
        else None
    )
    if by_field:
        metrics["macro_field_accuracy"] = sum(pct(v) for v in by_field.values()) / len(
            by_field
        )
    if by_subfield:
        metrics["macro_subfield_accuracy"] = sum(
            pct(v) for v in by_subfield.values()
        ) / len(by_subfield)
    if config["name"] == "ifeval":
        for mode in ("strict", "loose"):
            metrics["prompt_" + mode] = pct(
                [r["score"]["prompt_" + mode] for r in scored]
            )
            metrics["instruction_" + mode] = pct(
                [v for r in scored for v in r["score"]["instruction_" + mode]]
            )

    complete = len(scored) == expected and not any(
        r.get("status") != "ok" for r in records
    )
    primary = config["primary_metric"]
    primary_value = metrics.get(primary)
    return dict(
        status="complete" if complete else "incomplete",
        expected_generations=expected,
        scored_generations=len(scored),
        api_errors=sum(r.get("status") != "ok" for r in records),
        grading_errors=sum("grading_error" in r for r in records),
        truncated_generations=sum(
            r.get("finish_reason") == "length" for r in successful
        ),
        parse_failures=sum(r["score"]["parse_failed"] for r in scored),
        metrics=metrics,
        primary_metric=primary,
        report_reference=config["report_score"],
        delta_from_report=(
            primary_value - config["report_score"]
            if complete and reference_comparable and primary_value is not None
            else None
        ),
        reference_comparable=bool(reference_comparable),
        by_category=category_scores,
        by_repeat={key: pct(values) for key, values in sorted(by_repeat.items())},
        comparison_note=config["comparison_note"],
    )
