"""CLI training entry point — driven by Hydra config."""

from __future__ import annotations

import hydra
import mlflow
import torch
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import DataModule
from src.evaluation.metrics import compute_metrics, per_class_report, plot_confusion_matrix, print_classification_report


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")
    torch.manual_seed(cfg.project.seed)

    mlflow.set_tracking_uri(cfg.project.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.project.experiment_name)

    with mlflow.start_run(run_name=cfg.model.name) as run:
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))  # type: ignore[arg-type]

        dm = DataModule(cfg)
        dm.prepare()
        label_names = dm.get_labels()

        if cfg.model.name == "baseline":
            _train_baseline(cfg, dm, label_names, run)
        elif cfg.model.name == "transformer":
            _train_transformer(cfg, dm, label_names, run)
        else:
            raise ValueError(f"Unknown model: {cfg.model.name}")


def _train_baseline(cfg: DictConfig, dm: DataModule, label_names: list[str], run: object) -> None:
    from src.models.baseline import TFIDFXGBoostClassifier

    train = dm.get_raw_split("train")
    val = dm.get_raw_split("validation")
    test = dm.get_raw_split("test")

    model = TFIDFXGBoostClassifier(cfg)
    model.label_names = label_names
    model.fit(
        train["texts"],
        train["labels"],
        eval_set=(val["texts"], val["labels"]),
    )

    preds = model.predict(test["texts"]).tolist()
    proba = model.predict_proba(test["texts"])
    metrics = compute_metrics(test["labels"], preds, proba, label_names)
    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})

    print_classification_report(test["labels"], preds, label_names, "Baseline Test Results")
    plot_confusion_matrix(test["labels"], preds, label_names, save_path=None)
    model.save(f"models/baseline_{run.info.run_id[:8]}.pkl")  # type: ignore[union-attr]

    logger.info(f"Baseline test metrics: {metrics}")
    _log_model_to_mlflow(model, "baseline", label_names)


def _train_transformer(cfg: DictConfig, dm: DataModule, label_names: list[str], run: object) -> None:
    from src.models.transformer import SentimentClassifier, TransformerTrainer, get_tokenizer

    tokenizer = get_tokenizer(cfg.model.pretrained_model_name)

    train_ds = dm.to_torch_dataset("train", tokenizer)
    val_ds = dm.to_torch_dataset("validation", tokenizer)
    test_ds = dm.to_torch_dataset("test", tokenizer)

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,
                              num_workers=cfg.training.dataloader_num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size * 2, shuffle=False,
                            num_workers=cfg.training.dataloader_num_workers)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size * 2, shuffle=False,
                             num_workers=cfg.training.dataloader_num_workers)

    model = SentimentClassifier(cfg, num_labels=len(label_names))
    trainer = TransformerTrainer(model, cfg)
    val_metrics = trainer.train(train_loader, val_loader, mlflow_run=run)
    logger.info(f"Best val metrics: {val_metrics}")

    trainer.load_best()
    test_metrics = trainer._evaluate(test_loader)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    logger.info(f"Test metrics: {test_metrics}")

    _log_model_to_mlflow(model, "transformer", label_names)


def _log_model_to_mlflow(model: object, name: str, label_names: list[str]) -> None:
    import mlflow.pyfunc

    class ModelWrapper(mlflow.pyfunc.PythonModel):
        def __init__(self, m: object) -> None:
            self._m = m

        def predict(self, context: object, model_input: object) -> object:  # type: ignore[override]
            import pandas as pd
            assert isinstance(model_input, pd.DataFrame)
            texts = model_input["text"].tolist()
            if hasattr(self._m, "predict_proba"):
                return self._m.predict_proba(texts)
            import torch, numpy as np
            self._m.eval()  # type: ignore[union-attr]
            return np.array([])

    mlflow.pyfunc.log_model(
        artifact_path=name,
        python_model=ModelWrapper(model),
    )
    logger.info(f"Model logged to MLflow as '{name}'")


if __name__ == "__main__":
    main()
