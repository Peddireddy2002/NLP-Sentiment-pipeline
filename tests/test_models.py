"""Unit tests for model classes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.evaluation.metrics import compute_metrics


class TestComputeMetrics:
    def test_perfect_predictions(self) -> None:
        y = [0, 1, 2, 0, 1]
        m = compute_metrics(y, y)
        assert m["accuracy"] == pytest.approx(1.0)
        assert m["f1_macro"] == pytest.approx(1.0)
        assert m["mcc"] == pytest.approx(1.0)

    def test_random_predictions(self) -> None:
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [1, 0, 2, 0, 2, 1]
        m = compute_metrics(y_true, y_pred)
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["f1_macro"] <= 1.0

    def test_with_proba(self) -> None:
        y_true = [0, 1, 2]
        y_pred = [0, 1, 2]
        proba = np.eye(3)
        m = compute_metrics(y_true, y_pred, y_proba=proba)
        assert "roc_auc_ovr" in m
        assert m["roc_auc_ovr"] == pytest.approx(1.0)


class TestBaselineClassifier:
    def _make_cfg(self) -> object:
        return OmegaConf.create({
            "model": {
                "name": "baseline",
                "tfidf": {
                    "max_features": 1000,
                    "ngram_range": [1, 1],
                    "sublinear_tf": True,
                    "min_df": 1,
                },
                "xgboost": {
                    "n_estimators": 10,
                    "max_depth": 3,
                    "learning_rate": 0.1,
                    "subsample": 1.0,
                    "colsample_bytree": 1.0,
                    "eval_metric": "mlogloss",
                    "tree_method": "hist",
                    "device": "cpu",
                },
            }
        })

    def test_fit_and_predict(self) -> None:
        from src.models.baseline import TFIDFXGBoostClassifier

        cfg = self._make_cfg()
        texts = ["I love this", "I hate this", "Neutral text", "Great product", "Terrible service"] * 4
        labels = [1, 0, 2, 1, 0] * 4

        clf = TFIDFXGBoostClassifier(cfg)
        clf.fit(texts, labels)
        preds = clf.predict(texts[:3])
        assert len(preds) == 3

    def test_predict_proba_shape(self) -> None:
        from src.models.baseline import TFIDFXGBoostClassifier

        cfg = self._make_cfg()
        texts = ["happy"] * 10
        labels = [0] * 5 + [1] * 5

        clf = TFIDFXGBoostClassifier(cfg)
        clf.fit(texts, labels)
        proba = clf.predict_proba(texts[:3])
        assert proba.shape == (3, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
