"""FastAPI serving layer for the NLP pipeline."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.api.predictor import Predictor
from src.api.schemas import BatchPredictRequest, BatchPredictResponse, PredictRequest, PredictResponse

_predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _predictor
    logger.info("Loading model...")
    _predictor = Predictor.from_registry()
    logger.info("Model loaded ✓")
    yield
    _predictor = None


app = FastAPI(
    title="NLP Sentiment & Intent API",
    description="Production-grade multi-class sentiment and intent classification.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time(request: Request, call_next: object) -> JSONResponse:  # type: ignore[type-arg]
    start = time.perf_counter()
    response = await call_next(request)  # type: ignore[operator, misc]
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
    return response


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": _predictor.model_name if _predictor else "not loaded"}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return _predictor.predict_one(request)


@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return _predictor.predict_batch(request)
