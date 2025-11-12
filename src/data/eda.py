"""Exploratory data analysis utilities for the PlantDoc dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/processed/metadata/splits.csv"),
        help="CSV file produced by the preprocessing step containing split/class information.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/eda"),
        help="Directory where EDA plots will be saved.",
    )
    return parser.parse_args()


def load_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Metadata file {path} not found. Run src/data/preprocess.py first."
        )
    return pd.read_csv(path)


def plot_class_distribution(metadata: pd.DataFrame, output_dir: Path) -> None:
    """Plot class distribution for each split."""

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 6))
    sns.countplot(data=metadata, x="class", hue="split")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plot_path = output_dir / "class_distribution.png"
    plt.savefig(plot_path)
    plt.close()
    logging.info("Saved class distribution plot to %s", plot_path)


def main() -> None:
    args = parse_args()
    metadata = load_metadata(args.metadata)

    logging.info("Loaded metadata with %d records", len(metadata))
    plot_class_distribution(metadata, args.output)
    logging.info("EDA completed. Additional analyses can be added to this module as needed.")


if __name__ == "__main__":
    main()
