"""Prepare the official ScreenSpot-Pro release for Qwen3-VL grounding."""

import argparse
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


DATA_ROOT = Path(__file__).resolve().parents[2] / "datasets" / "screenspot-pro"
SEED = 42


def load_rows(raw_dir: Path) -> list[dict]:
    annotation_files = sorted((raw_dir / "annotations").glob("*.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No annotation JSON files in {raw_dir / 'annotations'}")

    rows = []
    for annotation_file in annotation_files:
        for sample in json.loads(annotation_file.read_text(encoding="utf-8")):
            image_path = raw_dir / "images" / sample["img_filename"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            width, height = sample["img_size"]
            x1, y1, x2, y2 = sample["bbox"]
            if not (width > 0 and height > 0 and x1 < x2 and y1 < y2):
                raise ValueError(f"Invalid image dimensions or bounding box for {sample['id']}")
            bbox = [
                1000.0 * x1 / width,
                1000.0 * y1 / height,
                1000.0 * x2 / width,
                1000.0 * y2 / height,
            ]
            center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            rows.append(
                {
                    "id": str(sample["id"]),
                    "problem": sample["instruction"],
                    "images": [str(image_path)],
                    "answer": json.dumps({"bbox": bbox, "center": center}),
                    "data_type": sample.get("ui_type"),
                    "data_source": sample.get("application"),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DATA_ROOT / "raw")
    parser.add_argument("--out-dir", type=Path, default=DATA_ROOT / "easyr1")
    args = parser.parse_args()

    rows = load_rows(args.raw_dir.resolve())
    if len(rows) < 2:
        raise ValueError("At least two annotations are required for a train/validation split")

    random.Random(SEED).shuffle(rows)
    split = int(len(rows) * 0.9)
    train, validation = rows[:split], rows[split:]
    train_images = {row["images"][0] for row in train}
    validation_images = {row["images"][0] for row in validation}
    manifest = {
        "total": len(rows),
        "train": len(train),
        "validation": len(validation),
        "split_unit": "instruction",
        "seed": SEED,
        "shared_screenshots": len(train_images & validation_images),
        "coordinate_system": "[0,1000]",
        "bbox_format": "[x1,y1,x2,y2]",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train", train), ("validation", validation)):
        pq.write_table(pa.Table.from_pylist(subset), args.out_dir / f"{name}.parquet")
    metadata = json.dumps(manifest, indent=2) + "\n"
    (args.out_dir / "manifest.json").write_text(metadata, encoding="utf-8")
    print(metadata, end="")


if __name__ == "__main__":
    main()
