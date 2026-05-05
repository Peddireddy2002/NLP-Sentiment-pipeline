"""Evaluation metrics with classification reports and confusion matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def compute_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_proba: Optional[np.ndarray] = None,
    label_names: Optional[list[str]] = None,
) -> dict[str, float]:
    """Compute comprehensive classification metrics."""
    metrics: dict[str, float] = {
        "accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except ValueError as e:
            logger.warning(f"ROC-AUC not computed: {e}")

    return metrics


def print_classification_report(
    y_true: list[int],
    y_pred: list[int],
    label_names: Optional[list[str]] = None,
    title: str = "Classification Report",
) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            zero_division=0,
            digits=4,
        )
    )


def plot_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    label_names: Optional[list[str]] = None,
    save_path: Optional[Path] = None,
    normalize: bool = True,
) -> None:
    """Save a confusion matrix heatmap."""
    norm = "true" if normalize else None
    cm = confusion_matrix(y_true, y_pred, normalize=norm)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_names,
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=".2f" if normalize else "d")
    ax.set_title("Confusion Matrix (row-normalised)" if normalize else "Confusion Matrix")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        logger.info(f"Confusion matrix saved → {save_path}")
    plt.close(fig)


def per_class_report(
    y_true: list[int],
    y_pred: list[int],
    label_names: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Return per-class precision/recall/F1 as a DataFrame."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report).T
    return df.round(4)
