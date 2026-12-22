from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
import torch
from fastapi import BackgroundTasks, FastAPI

from src.serving.db import init_db, insert_prediction_log
from src.serving.model_loader import LoadedBundle, ModelRegistryManager
from src.serving.schemas import PredictionRequest, PredictionResponse
from src.serving.db import update_actual_labels
from src.serving.schemas import FeedbackBatchRequest, FeedbackBatchResponse

CHALLENGER_TIMEOUT_SEC = 0.5
registry = ModelRegistryManager()

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    registry.load_models()
    yield

app = FastAPI(title="Shadow ML Platform - CTR Router", lifespan=lifespan)

def _score_challenger(bundle: LoadedBundle, df: pd.DataFrame) -> tuple[float, float]:
    start = time.perf_counter()
    x_num, x_cat = bundle.preprocessor.transform_for_nn(df)
    with torch.no_grad():
        logits = bundle.challenger_model(
            torch.from_numpy(x_num),
            torch.from_numpy(x_cat)
        )
        prob = float(torch.sigmoid(logits).item())
    latency_ms = (time.perf_counter() - start) * 1000.0
    return prob, latency_ms

async def run_challenger_and_log(
        request_id: str,
        features: dict[str, Any],
        bundle: LoadedBundle,
    champion_prob: float,
    champion_latency_ms: float,
) -> None:
    challenger_prob: float | None = None
    challenger_latency_ms: float | None = None
    challenger_status = "ok"

    if bundle.challenger_model is None:
        challenger_status = "unavailable"

    else:
        try:
            df = pd.DataFrame([features])
            challenger_prob, challenger_latency_ms = await asyncio.wait_for(
                asyncio.to_thread(_score_challenger, bundle, df),
                timeout=CHALLENGER_TIMEOUT_SEC,
            )
        except TimeoutError:
            challenger_status = "timeout"
        except Exception as exc:
            challenger_status = f"error:{type(exc).__name__}"

    await asyncio.to_thread(
        insert_prediction_log,
        request_id,
        features,
        bundle.champion_version,
        champion_prob,
        champion_latency_ms,
        bundle.challenger_version,
        challenger_prob,
        challenger_latency_ms,
        challenger_status,
    )

@app.get("/health")
def health() -> dict[str, Any]:
    bundle = registry.bundle
    return {
        "status": "ok",
        "champion_version": bundle.champion_version,
        "challenger_version": bundle.challenger_version,
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    background_tasks: BackgroundTasks,
) -> PredictionResponse:
    bundle = registry.bundle 
    features = payload.model_dump()
    request_id = str(uuid.uuid4())

    start = time.perf_counter()
    df = pd.DataFrame([features])
    x_xgb = bundle.preprocessor.transform_for_xgb(df)
    champion_prob = float(bundle.champion_model.predict_proba(x_xgb)[0, 1])
    champion_latency_ms = (time.perf_counter() - start) * 1000.0

    background_tasks.add_task(
        run_challenger_and_log,
        request_id,
        features,
        bundle,
        champion_prob,
        champion_latency_ms,
    )

    return PredictionResponse(
        request_id=request_id,
        click_probability=round(champion_prob, 6),
        predicted_click=int(champion_prob >= 0.5),
        model_version=bundle.champion_version,
        latency_ms=round(champion_latency_ms, 3),
    )

@app.post("/reload-models")
def reload_models() -> dict[str, Any]:
    bundle = registry.load_models()
    return {
        "status": "reloaded",
        "champion_version": bundle.champion_version,
        "challenger_version": bundle.challenger_version,
    }

@app.post("/feedback", response_model=FeedbackBatchResponse)
def ingest_feedback(payload: FeedbackBatchRequest) -> FeedbackBatchResponse:
    records = [item.model_dump() for item in payload.records]
    updated = update_actual_labels(records)
    return FeedbackBatchResponse(updated_rows=updated)