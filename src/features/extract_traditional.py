"""Extract handcrafted image features for classical machine learning models."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")

SUPPORTED_FEATURES = {"hog", "lbp"}


@dataclass
class FeatureConfig:
    dataset_dir: Path
    output_dir: Path
    feature_type: str
    cell_size: int = 8
    block_size: int = 2
    bins: int = 9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/train"), help="Directory with processed training images.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/features"), help="Directory to save extracted features.")
    parser.add_argument("--feature", choices=SUPPORTED_FEATURES, default="hog", help="Feature descriptor to compute.")
    parser.add_argument("--cell-size", type=int, default=8, help="Cell size parameter for HOG/LBP features.")
    parser.add_argument("--block-size", type=int, default=2, help="Block size (HOG only).")
    parser.add_argument("--bins", type=int, default=9, help="Number of histogram bins (HOG only).")
    return parser.parse_args()


def compute_hog(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    hog = cv2.HOGDescriptor(
        _winSize=(image.shape[1] // config.cell_size * config.cell_size,
                  image.shape[0] // config.cell_size * config.cell_size),
        _blockSize=(config.block_size * config.cell_size, config.block_size * config.cell_size),
        _blockStride=(config.cell_size, config.cell_size),
        _cellSize=(config.cell_size, config.cell_size),
        _nbins=config.bins,
    )
    return hog.compute(image).flatten()


def compute_lbp(image: np.ndarray, config: FeatureConfig) -> np.ndarray:
    radius = max(config.cell_size // 2, 1)
    n_points = 8 * radius
    lbp_image = local_binary_pattern(image, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp_image.ravel(), bins=n_points + 2, range=(0, n_points + 2), density=True)
    return hist


def load_images(dataset_dir: Path) -> List[Path]:
    return sorted([path for path in dataset_dir.rglob("*.png")])


def extract_features(paths: List[Path], config: FeatureConfig) -> Dict[str, np.ndarray]:
    feature_store: Dict[str, np.ndarray] = {}
    for image_path in paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            logging.warning("Failed to read %s. Skipping.", image_path)
            continue
        if config.feature_type == "hog":
            descriptor = compute_hog(image, config)
        else:
            descriptor = compute_lbp(image, config)
        feature_store[str(image_path)] = descriptor
    return feature_store


def save_features(feature_store: Dict[str, np.ndarray], output_dir: Path, config: FeatureConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / f"{config.feature_type}_features.joblib"
    metadata_path = output_dir / f"{config.feature_type}_metadata.json"

    joblib.dump(feature_store, features_path)
    metadata = {
        "feature_type": config.feature_type,
        "num_samples": len(feature_store),
        "descriptor_length": int(next(iter(feature_store.values())).shape[0]) if feature_store else 0,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    logging.info("Saved %s features for %d images to %s", config.feature_type, len(feature_store), features_path)


def main() -> None:
    args = parse_args()
    config = FeatureConfig(
        dataset_dir=args.dataset,
        output_dir=args.output,
        feature_type=args.feature,
        cell_size=args.cell_size,
        block_size=args.block_size,
        bins=args.bins,
    )

    image_paths = load_images(config.dataset_dir)
    if not image_paths:
        logging.error("No processed images found in %s", config.dataset_dir)
        return

    logging.info("Extracting %s features from %d images", config.feature_type, len(image_paths))
    features = extract_features(image_paths, config)
    save_features(features, config.output_dir, config)

    summary = pd.DataFrame({"image_path": list(features.keys())})
    summary["descriptor_length"] = [features[path].shape[0] for path in summary["image_path"]]
    summary.to_csv(config.output_dir / f"{config.feature_type}_summary.csv", index=False)
    logging.info("Feature extraction completed.")


if __name__ == "__main__":
    main()
