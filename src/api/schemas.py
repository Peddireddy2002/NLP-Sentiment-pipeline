"""Pydantic v2 request/response schemas."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8192, description="Input text to classify.")
    return_probabilities: bool = Field(default=False, description="Include class probabilities.")

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: Optional[dict[str, float]] = None
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    return_probabilities: bool = False

    @field_validator("texts")
    @classmethod
    def strip_texts(cls, v: list[str]) -> list[str]:
        return [t.strip() for t in v]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_latency_ms: float
