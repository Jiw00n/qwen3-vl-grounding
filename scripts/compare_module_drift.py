#!/usr/bin/env python3

import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


ROOT = Path("/home/kwangryeol/workspace/Qwen3-8B-Instruct")

BASE = ROOT / "Qwen3-VL-8B-Instruct"

CHECKPOINTS = {
    "step 60": (
        ROOT
        / "easyr1/checkpoints/qwen3_vl_gui_specialization/"
          "qwen3_vl_8b_screenspot_v2_grpo/"
          "global_step_60/actor/huggingface"
    ),
    "step 213": (
        ROOT
        / "easyr1/checkpoints/qwen3_vl_gui_specialization/"
          "qwen3_vl_8b_screenspot_v2_grpo/"
          "global_step_213/actor/huggingface"
    ),
}


def load_index(model_dir: Path):
    index_path = model_dir / "model.safetensors.index.json"

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    with index_path.open() as f:
        index = json.load(f)

    return index["weight_map"]


def classify_parameter(name: str):
    """
    Qwen3-VL parameter grouping.

    Vision:
        visual encoder + visual merger/projector residing under visual.*

    LLM:
        language model + lm_head

    Anything else is reported separately rather than silently assigned.
    """

    lname = name.lower()

    vision_patterns = (
        "model.visual.",
        "visual.",
        "vision_tower.",
        "vision_model.",
    )

    llm_patterns = (
        "model.language_model.",
        "language_model.",
        "lm_head.",
    )

    if lname.startswith(vision_patterns):
        return "Vision"

    if lname.startswith(llm_patterns):
        return "LLM"

    return "Other"


def open_shards(stack, model_dir, weight_map):
    handles = {}

    for shard in sorted(set(weight_map.values())):
        handles[shard] = stack.enter_context(
            safe_open(
                str(model_dir / shard),
                framework="pt",
                device="cpu",
            )
        )

    return handles


def compare(base_dir: Path, ckpt_dir: Path):
    base_map = load_index(base_dir)
    ckpt_map = load_index(ckpt_dir)

    base_names = set(base_map)
    ckpt_names = set(ckpt_map)

    if base_names != ckpt_names:
        print("Parameter-name mismatch:")
        print("  base only :", len(base_names - ckpt_names))
        print("  ckpt only :", len(ckpt_names - base_names))

        raise RuntimeError(
            "Base and checkpoint do not contain identical parameter sets."
        )

    stats = {
        "Vision": {
            "delta_sq": 0.0,
            "base_sq": 0.0,
            "numel": 0,
            "tensors": 0,
        },
        "LLM": {
            "delta_sq": 0.0,
            "base_sq": 0.0,
            "numel": 0,
            "tensors": 0,
        },
        "Other": {
            "delta_sq": 0.0,
            "base_sq": 0.0,
            "numel": 0,
            "tensors": 0,
        },
    }

    other_names = []

    with ExitStack() as stack:
        base_shards = open_shards(stack, base_dir, base_map)
        ckpt_shards = open_shards(stack, ckpt_dir, ckpt_map)

        names = sorted(base_names)

        for i, name in enumerate(names, 1):
            group = classify_parameter(name)

            if group == "Other":
                other_names.append(name)

            base_tensor = base_shards[base_map[name]].get_tensor(name)
            ckpt_tensor = ckpt_shards[ckpt_map[name]].get_tensor(name)

            if base_tensor.shape != ckpt_tensor.shape:
                raise RuntimeError(
                    f"Shape mismatch for {name}: "
                    f"{base_tensor.shape} vs {ckpt_tensor.shape}"
                )

            # Float32 accumulation is sufficient and avoids fp16/bf16 overflow.
            base_float = base_tensor.float()
            ckpt_float = ckpt_tensor.float()

            delta = ckpt_float - base_float

            stats[group]["delta_sq"] += (
                delta.double().square().sum().item()
            )

            stats[group]["base_sq"] += (
                base_float.double().square().sum().item()
            )

            stats[group]["numel"] += base_tensor.numel()
            stats[group]["tensors"] += 1

            del base_tensor
            del ckpt_tensor
            del base_float
            del ckpt_float
            del delta

            if i % 100 == 0:
                print(
                    f"\rProcessed {i}/{len(names)} tensors",
                    end="",
                    flush=True,
                )

    print()

    result = {}

    for group, x in stats.items():
        if x["base_sq"] == 0:
            drift = float("nan")
        else:
            drift = (
                math.sqrt(x["delta_sq"])
                / math.sqrt(x["base_sq"])
                * 100
            )

        result[group] = {
            "relative_l2_percent": drift,
            "numel": x["numel"],
            "tensors": x["tensors"],
        }

    return result, other_names


def main():
    all_results = {}

    for checkpoint_name, checkpoint_path in CHECKPOINTS.items():
        print()
        print("=" * 70)
        print(checkpoint_name)
        print(checkpoint_path)
        print("=" * 70)

        result, other_names = compare(BASE, checkpoint_path)

        all_results[checkpoint_name] = result

        for group in ["Vision", "LLM", "Other"]:
            r = result[group]
            print(
                f"{group:<8}: "
                f"{r['relative_l2_percent']:.6f}% "
                f"(params={r['numel']:,}, tensors={r['tensors']})"
            )

        if other_names:
            print()
            print("Unclassified parameter names:")
            for name in other_names[:30]:
                print(" ", name)

    print()
    print("Final table")
    print()

    print("| checkpoint | Vision | LLM |")
    print("|---|---:|---:|")

    for checkpoint_name in CHECKPOINTS:
        vision = all_results[checkpoint_name]["Vision"][
            "relative_l2_percent"
        ]
        llm = all_results[checkpoint_name]["LLM"][
            "relative_l2_percent"
        ]

        print(
            f"| {checkpoint_name} | "
            f"{vision:.6f}% | "
            f"{llm:.6f}% |"
        )


if __name__ == "__main__":
    main()
