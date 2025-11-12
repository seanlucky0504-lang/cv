"""Utility script to download the PlantDoc dataset.

This module provides a reproducible entry-point for fetching the dataset from
an official source. It intentionally avoids embedding the exact download URL to
keep the template flexible—update the `DATASET_SOURCES` map with the mirrors
that your team decides to rely on.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import tarfile
from pathlib import Path
from typing import Dict

import requests

# Configure default logging format for all data scripts.
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
)

DATASET_SOURCES: Dict[str, str] = {
    "official": "https://example.com/plantdoc-dataset.tar.gz",
    # Add additional mirrors (e.g., Kaggle, personal storage) as needed.
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options.

    Returns
    -------
    argparse.Namespace
        Object containing CLI arguments.
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("data/raw"),
        help="Directory where the dataset archive will be stored.",
    )
    parser.add_argument(
        "--source",
        choices=DATASET_SOURCES.keys(),
        default="official",
        help="Dataset source identifier registered in DATASET_SOURCES.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="If provided, extracts the archive into the destination folder.",
    )
    parser.add_argument(
        "--checksum",
        type=str,
        default="",
        help="Optional SHA256 checksum to verify archive integrity.",
    )
    return parser.parse_args()


def download_file(url: str, destination: Path) -> Path:
    """Download a file from a URL to a destination path.

    Parameters
    ----------
    url:
        HTTP/HTTPS URL pointing to the dataset archive.
    destination:
        Directory where the archive should be saved.

    Returns
    -------
    Path
        Path to the downloaded file.
    """

    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / Path(url).name

    logging.info("Downloading PlantDoc dataset from %s", url)
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with archive_path.open("wb") as file_handle:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                file_handle.write(chunk)

    logging.info("Dataset downloaded to %s", archive_path)
    return archive_path


def verify_checksum(archive_path: Path, checksum: str) -> None:
    """Validate the archive checksum when provided."""

    if not checksum:
        logging.warning("No checksum provided—skipping integrity verification.")
        return

    logging.info("Verifying SHA256 checksum for %s", archive_path)
    hash_sha256 = hashlib.sha256()
    with archive_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            hash_sha256.update(chunk)

    digest = hash_sha256.hexdigest()
    if digest != checksum:
        raise ValueError(
            f"Checksum mismatch: expected {checksum} but found {digest}."
        )
    logging.info("Checksum validation succeeded.")


def extract_archive(archive_path: Path, destination: Path) -> None:
    """Extract the downloaded archive into the destination directory."""

    logging.info("Extracting %s", archive_path)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=destination)
    logging.info("Extraction completed.")


def main() -> None:
    args = parse_args()
    url = DATASET_SOURCES[args.source]
    archive_path = download_file(url, args.destination)
    verify_checksum(archive_path, args.checksum)

    if args.extract:
        extract_archive(archive_path, args.destination)

    logging.info("Dataset preparation finished. Update DATASET_SOURCES as needed.")


if __name__ == "__main__":
    main()
