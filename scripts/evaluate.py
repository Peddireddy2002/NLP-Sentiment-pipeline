"""Standalone evaluation script — loads model from MLflow and evaluates on test set."""

from __future__ import annotations

from pathlib import Path

import hydra
import mlflow
from loguru import logger
from omegaconf import DictConfig

from src.data.dataset import DataModule
from src.evaluation.metrics import (
    compute_metrics,
    per_class_report,
    plot_confusion_matrix,
    print_classification_report,
)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    mlflow.set_tracking_uri(cfg.project.mlflow_tracking_uri)

    dm = DataModule(cfg)
    dm.prepare()
    label_names = dm.get_labels()
    test_data = dm.get_raw_split("test")
    texts, labels = test_data["texts"], test_data["labels"]

    model_uri = f"models:/{cfg.model.name}-classifier/Production"
    logger.info(f"Loading model from {model_uri}")

    try:
        loaded = mlflow.pyfunc.load_model(model_uri)
    except Exception as e:
        logger.error(f"Could not load from registry: {e}")
        return

    import pandas as pd
    import numpy as np

    df = pd.DataFrame({"text": texts})
    raw = loaded.predict(df)

    if isinstance(raw, np.ndarray) and raw.ndim == 2:
        preds = raw.argmax(axis=1).tolist()
        proba = raw
    else:
        preds = [int(r) for r in raw]
        proba = None

    metrics = compute_metrics(labels, preds, proba, label_names)
    print_classification_report(labels, preds, label_names, "Test Set Evaluation")

    df_report = per_class_report(labels, preds, label_names)
    print(df_report.to_string())

    report_dir = Path(cfg.paths.reports_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    df_report.to_csv(report_dir / "per_class_metrics.csv")
    plot_confusion_matrix(labels, preds, label_names, save_path=report_dir / "confusion_matrix.png")

    logger.info(f"Final metrics: {metrics}")


if __name__ == "__main__":
    main()
