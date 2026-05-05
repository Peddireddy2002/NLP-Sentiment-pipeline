"""Model inference wrapper — loads from MLflow registry."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.pyfunc
import numpy as np
from loguru import logger

from src.api.schemas import BatchPredictRequest, BatchPredictResponse, PredictRequest, PredictResponse
from src.data.preprocessing import get_default_preprocessor

_LABEL_NAMES = ["sadness", "joy", "love", "anger", "fear", "surprise"]


class Predictor:
    def __init__(self, model: mlflow.pyfunc.PyFuncModel, model_name: str = "unknown") -> None:
        self.model = model
        self.model_name = model_name
        self.preprocessor = get_default_preprocessor()

    @classmethod
    def from_registry(
        cls,
        model_name: str = "sentiment-classifier",
        stage: str = "Production",
        tracking_uri: str = "http://localhost:5000",
    ) -> "Predictor":
        mlflow.set_tracking_uri(tracking_uri)
        try:
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/{stage}")
            logger.info(f"Loaded '{model_name}' from MLflow ({stage})")
        except Exception as e:
            logger.warning(f"MLflow load failed ({e}). Falling back to local checkpoint.")
            model = mlflow.pyfunc.load_model("models/best_transformer")
        return cls(model=model, model_name=model_name)

    def _run_inference(self, texts: list[str]) -> tuple[list[str], list[float], Optional[list[dict[str, float]]]]:
        cleaned = [self.preprocessor.clean(t) for t in texts]
        import pandas as pd
        df = pd.DataFrame({"text": cleaned})
        raw = self.model.predict(df)

        if isinstance(raw, np.ndarray) and raw.ndim == 2:
            # Probability matrix
            proba = raw
            indices = proba.argmax(axis=1).tolist()
            confs = proba.max(axis=1).tolist()
            sentiments = [_LABEL_NAMES[i] for i in indices]
            proba_dicts = [
                {_LABEL_NAMES[j]: float(p) for j, p in enumerate(row)}
                for row in proba
            ]
        else:
            # Label predictions only
            sentiments = [str(r) for r in raw]
            confs = [1.0] * len(sentiments)
            proba_dicts = None  # type: ignore[assignment]

        return sentiments, confs, proba_dicts

    def predict_one(self, req: PredictRequest) -> PredictResponse:
        t0 = time.perf_counter()
        sentiments, confs, proba_dicts = self._run_inference([req.text])
        latency = (time.perf_counter() - t0) * 1000
        return PredictResponse(
            sentiment=sentiments[0],
            confidence=confs[0],
            probabilities=proba_dicts[0] if req.return_probabilities and proba_dicts else None,
            latency_ms=round(latency, 2),
        )

    def predict_batch(self, req: BatchPredictRequest) -> BatchPredictResponse:
        t0 = time.perf_counter()
        sentiments, confs, proba_dicts = self._run_inference(req.texts)
        total_latency = (time.perf_counter() - t0) * 1000
        per_item = total_latency / len(req.texts)

        preds = [
            PredictResponse(
                sentiment=s,
                confidence=c,
                probabilities=pd if req.return_probabilities and proba_dicts else None,
                latency_ms=round(per_item, 2),
            )
            for s, c, pd in zip(sentiments, confs, proba_dicts or [None] * len(sentiments))
        ]
        return BatchPredictResponse(predictions=preds, total_latency_ms=round(total_latency, 2))
