"""Downloads the dataset from HuggingFace Hub and caches locally."""

from __future__ import annotations

from pathlib import Path

from datasets import load_dataset
from loguru import logger

DATASET = "dair-ai/emotion"
CACHE_DIR = Path("data/processed")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading dataset '{DATASET}'...")
    ds = load_dataset(DATASET, cache_dir=str(CACHE_DIR))
    logger.info(f"Dataset downloaded:\n{ds}")
    for split, d in ds.items():  # type: ignore[union-attr]
        logger.info(f"  {split}: {len(d):,} samples")


if __name__ == "__main__":
    main()
