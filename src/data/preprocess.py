"""Dataset preprocessing utilities for PlantDoc.

The script checks dataset integrity, creates train/val/test splits, resizes
images, and exports metadata describing the processed dataset.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


@dataclass
class PreprocessConfig:
    """Configuration options controlling the preprocessing pipeline."""

    input_dir: Path
    output_dir: Path
    image_size: Tuple[int, int] = (256, 256)
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    image_format: str = "png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw"), help="Directory with raw PlantDoc images.")
    parser.add_argument("--output", type=Path, default=Path("data/processed"), help="Destination directory for processed data.")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(256, 256), help="Target image width and height.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio from the training pool.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio from the full dataset.")
    parser.add_argument("--format", type=str, default="png", help="Output image format (png, jpg, ...).")
    return parser.parse_args()


def collect_image_paths(input_dir: Path) -> List[Path]:
    """Collect all image paths from the dataset directory."""

    return sorted([path for path in input_dir.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png"}])


def stratified_split(labels: List[str], val_ratio: float, test_ratio: float) -> Tuple[List[int], List[int], List[int]]:
    """Generate stratified train/val/test indices using pandas for simplicity."""

    df = pd.DataFrame({"label": labels})
    test_split = df.groupby("label", group_keys=False).apply(lambda group: group.sample(frac=test_ratio, random_state=42))
    remaining = df.drop(test_split.index)
    val_split = remaining.groupby("label", group_keys=False).apply(lambda group: group.sample(frac=val_ratio / (1 - test_ratio), random_state=42))
    train_split = remaining.drop(val_split.index)
    return train_split.index.tolist(), val_split.index.tolist(), test_split.index.tolist()


def resize_and_save(image_path: Path, destination: Path, size: Tuple[int, int], image_format: str) -> None:
    """Resize an image and save it to the destination path."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize(size)
        resized.save(destination.with_suffix(f".{image_format}"))


def main() -> None:
    args = parse_args()
    config = PreprocessConfig(
        input_dir=args.input,
        output_dir=args.output,
        image_size=tuple(args.size),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        image_format=args.format,
    )

    logging.info("Collecting images from %s", config.input_dir)
    image_paths = collect_image_paths(config.input_dir)
    if not image_paths:
        logging.error("No images found. Please download the dataset first.")
        return

    labels = [path.parent.name for path in image_paths]
    train_idx, val_idx, test_idx = stratified_split(labels, config.val_ratio, config.test_ratio)

    metadata_records = []
    for split_name, indices in ("train", train_idx), ("val", val_idx), ("test", test_idx):
        for index in indices:
            src_path = image_paths[index]
            rel_path = Path(split_name) / src_path.parent.name / src_path.name
            dst_path = config.output_dir / rel_path
            resize_and_save(src_path, dst_path, config.image_size, config.image_format)
            metadata_records.append({
                "split": split_name,
                "class": src_path.parent.name,
                "source_path": str(src_path),
                "processed_path": str(dst_path.with_suffix(f".{config.image_format}")),
            })

    metadata_dir = config.output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_df = pd.DataFrame(metadata_records)
    metadata_df.to_csv(metadata_dir / "splits.csv", index=False)
    logging.info("Preprocessing complete. Processed data saved to %s", config.output_dir)


if __name__ == "__main__":
    main()
