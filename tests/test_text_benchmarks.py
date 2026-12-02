import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from text_benchmarks.data import corrected_choice_index
from text_benchmarks.scoring import aggregate, choice_answer, last_boxed


def test_last_boxed_nested_fraction():
    assert last_boxed(r"work ... \\boxed{\\frac{1}{576}}") == r"\\frac{1}{576}"


def test_choice_answer_explicit():
    assert choice_answer("Reasoning. The answer is (C).", ["a", "b", "c", "d"]) == "C"


def test_choice_answer_mmlu_pro_fallback():
    options = [str(i) for i in range(10)]
    assert choice_answer("Reasoning ends here. Therefore (J)", options, upstream_fallback=True) == "J"


def test_corrected_choice_letter_and_text():
    choices = ["red", "blue", "green", "yellow"]
    assert corrected_choice_index("C", choices) == 2
    assert corrected_choice_index(" blue ", choices) == 1


def test_aggregate_accuracy():
    config = {
        "name": "dummy",
        "primary_metric": "accuracy",
        "report_score": 50.0,
        "comparison_note": "test",
    }
    records = [
        {"status": "ok", "repeat": 0, "category": "x", "score": {"correct": True, "parse_failed": False}},
        {"status": "ok", "repeat": 0, "category": "x", "score": {"correct": False, "parse_failed": False}},
    ]
    result = aggregate(config, records, expected=2)
    assert result["status"] == "complete"
    assert result["metrics"]["accuracy"] == 50.0
