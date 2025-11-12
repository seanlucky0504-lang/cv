"""Aggregate and summarise evaluation metrics across experiments."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        help="One or more JSON files containing metrics from training scripts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/summary_metrics.csv"),
        help="Path to save the aggregated metrics table.",
    )
    return parser.parse_args()


def load_metrics(paths: List[Path]) -> List[Dict]:
    records = []
    for path in paths:
        with path.open("r") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            # History of epochs. Use the final epoch for summary.
            data = data[-1]
        data["source_file"] = str(path)
        records.append(data)
    return records


def main() -> None:
    args = parse_args()
    metrics_records = load_metrics(args.inputs)
    df = pd.DataFrame(metrics_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    logging.info("Aggregated metrics written to %s", args.output)


if __name__ == "__main__":
    main()
