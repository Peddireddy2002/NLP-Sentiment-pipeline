"""PyTorch Dataset wrappers for HuggingFace datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from datasets import DatasetDict, load_dataset
from loguru import logger
from omegaconf import DictConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.data.preprocessing import TextPreprocessor, get_default_preprocessor


class NLPDataset(Dataset):
    """Generic token-classification-ready dataset wrapper."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
        preprocessor: Optional[TextPreprocessor] = None,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.preprocessor = preprocessor or get_default_preprocessor()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = self.preprocessor.clean(self.texts[idx])
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


class DataModule:
    """Handles downloading, splitting, and creating DataLoaders."""

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self._raw: Optional[DatasetDict] = None

    def prepare(self) -> DatasetDict:
        cache_path = Path(self.cfg.data.cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Loading dataset: {self.cfg.data.dataset_name}")
        ds = load_dataset(
            self.cfg.data.dataset_name,
            cache_dir=str(cache_path),
        )
        assert isinstance(ds, DatasetDict)
        self._raw = ds
        return ds

    def get_labels(self) -> list[str]:
        """Return list of label strings from the dataset."""
        assert self._raw is not None, "Call prepare() first."
        return self._raw["train"].features[self.cfg.data.label_column].names

    def to_torch_dataset(
        self,
        split: str,
        tokenizer: PreTrainedTokenizerBase,
    ) -> NLPDataset:
        assert self._raw is not None, "Call prepare() first."
        data = self._raw[split]
        texts: list[str] = data[self.cfg.data.text_column]
        labels: list[int] = data[self.cfg.data.label_column]
        return NLPDataset(
            texts=texts,
            labels=labels,
            tokenizer=tokenizer,
            max_length=self.cfg.data.max_length,
        )

    def get_raw_split(self, split: str) -> dict[str, Any]:
        """Return raw text/label lists for sklearn-style models."""
        assert self._raw is not None, "Call prepare() first."
        data = self._raw[split]
        return {
            "texts": data[self.cfg.data.text_column],
            "labels": data[self.cfg.data.label_column],
        }
