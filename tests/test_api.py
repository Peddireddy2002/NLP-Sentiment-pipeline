"""Integration tests for FastAPI endpoints (mocked model)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def mock_predictor() -> MagicMock:
    from src.api.schemas import PredictResponse

    pred = MagicMock()
    pred.model_name = "test-model"
    pred.predict_one.return_value = PredictResponse(
        sentiment="joy",
        confidence=0.95,
        probabilities=None,
        latency_ms=12.5,
    )
    return pred


@pytest.fixture
def client(mock_predictor: MagicMock) -> TestClient:
    with patch("src.api.main._predictor", mock_predictor):
        return TestClient(app)


class TestHealthEndpoint:
    def test_health_ok(self, client: TestClient) -> None:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestPredictEndpoint:
    def test_predict_returns_sentiment(self, client: TestClient) -> None:
        r = client.post("/predict", json={"text": "I am so happy today!"})
        assert r.status_code == 200
        body = r.json()
        assert "sentiment" in body
        assert "confidence" in body
        assert 0.0 <= body["confidence"] <= 1.0

    def test_empty_text_rejected(self, client: TestClient) -> None:
        r = client.post("/predict", json={"text": ""})
        assert r.status_code == 422

    def test_missing_text_rejected(self, client: TestClient) -> None:
        r = client.post("/predict", json={})
        assert r.status_code == 422
