from __future__ import annotations

import json
import os
from typing import Any

from sqlalchemy import create_engine, text

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://shadow:shadowpass@127.0.0.1:5432/shadow_ml",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)

CREATE_PREDICTION_LOGS_SQL = """
CREATE TABLE IF NOT EXISTS prediction_logs (
    request_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    features JSONB NOT NULL,
    champion_version TEXT NOT NULL,
    champion_prob DOUBLE PRECISION NOT NULL,
    champion_latency_ms DOUBLE PRECISION NOT NULL,
    challenger_version TEXT,
    challenger_prob DOUBLE PRECISION,
    challenger_latency_ms DOUBLE PRECISION,
    challenger_status TEXT NOT NULL,
    actual_label INTEGER
);
"""

CREATE_DRIFT_REPORTS_SQL = """
CREATE TABLE IF NOT EXISTS drift_reports (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    window_size INTEGER NOT NULL,
    max_psi DOUBLE PRECISION NOT NULL,
    drifted_features INTEGER NOT NULL,
    disagreement_rate DOUBLE PRECISION NOT NULL,
    drift_detected BOOLEAN NOT NULL,
    report_payload JSONB NOT NULL
);
"""

def init_db() -> None:
    with engine.begin() as conn:
        conn.execute(text(CREATE_PREDICTION_LOGS_SQL))
        conn.execute(text(CREATE_DRIFT_REPORTS_SQL))

def insert_predictions_log(
        request_id: str,
    features: dict[str, Any],
    champion_version: str,
    champion_prob: float,
    champion_latency_ms: float,
    challenger_version: str | None,
    challenger_prob: float | None,
    challenger_latency_ms: float | None,
    challenger_status: str,
) -> None:
    sql = text(
        """
        INSERT INTO prediction_logs (
            request_id,
            features,
            champion_version,
            champion_prob,
            champion_latency_ms,
            challenger_version,
            challenger_prob,
            challenger_latency_ms,
            challenger_status
        ) VALUES (
            :request_id,
            CAST(:features AS jsonb),
            :champion_version,
            :champion_prob,
            :champion_latency_ms,
            :challenger_version,
            :challenger_prob,
            :challenger_latency_ms,
            :challenger_status
        )
"""
    )

    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "request_id": request_id,
                "features": json.dumps(features),
                "champion_version": champion_version,
                "champion_prob": champion_prob,
                "champion_latency_ms": champion_latency_ms,
                "challenger_version": challenger_version,
                "challenger_prob": challenger_prob,
                "challenger_latency_ms": challenger_latency_ms,
                "challenger_status": challenger_status,
            },
        )