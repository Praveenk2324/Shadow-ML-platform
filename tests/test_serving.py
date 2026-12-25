from __future__ import annotations

from typing import Any

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.serving import app as serving_app
from src.serving.model_loader import LoadedBundle


class DummyPreprocessor:
    def transform_for_xgb(self, df):
        return np.zeros((len(df), 39), dtype=np.float32)

    def transform_for_nn(self, df):
        return (
            np.zeros((len(df), 13), dtype=np.float32),
            np.zeros((len(df), 26), dtype=np.int64),
        )


class DummyChampion:
    def predict_proba(self, x):
        return np.array([[0.25, 0.75]] * len(x), dtype=np.float32)


class DummyChallenger(torch.nn.Module):
    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x_num.shape[0], dtype=torch.float32)


class FailingChallenger(torch.nn.Module):
    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("simulated inference crash")


def _sample_payload() -> dict[str, Any]:
    payload: dict[str, Any] = {f"I{i}": float(i) for i in range(1, 14)}
    payload.update({f"C{i}": f"hash_{i}" for i in range(1, 27)})
    return payload


def _setup_mocked_app(monkeypatch, challenger_model):
    logged_rows: list[dict[str, Any]] = []
    bundle = LoadedBundle(
        preprocessor=DummyPreprocessor(),
        champion_model=DummyChampion(),
        champion_version="1",
        challenger_model=challenger_model,
        challenger_version="2" if challenger_model is not None else None,
    )

    monkeypatch.setattr(serving_app, "init_db", lambda: None)
    monkeypatch.setattr(serving_app.registry, "load_models", lambda: bundle)
    serving_app.registry._bundle = bundle

    def fake_insert(**kwargs):
        logged_rows.append(kwargs)

    def fake_insert_positional(*args):
        keys = [
            "request_id",
            "features",
            "champion_version",
            "champion_prob",
            "champion_latency_ms",
            "challenger_version",
            "challenger_prob",
            "challenger_latency_ms",
            "challenger_status",
        ]
        logged_rows.append(dict(zip(keys, args)))

    monkeypatch.setattr(serving_app, "insert_prediction_log", fake_insert_positional)
    monkeypatch.setattr(serving_app, "update_actual_labels", lambda records: len(records))
    return logged_rows


def test_health_and_shadow_predict_logs_both_models(monkeypatch) -> None:
    logged_rows = _setup_mocked_app(monkeypatch, DummyChallenger())

    with TestClient(serving_app.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "champion_version": "1",
            "challenger_version": "2",
        }

        resp = client.post("/predict", json=_sample_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["click_probability"] == 0.75
        assert body["predicted_click"] == 1
        assert body["model_version"] == "1"

    assert len(logged_rows) == 1
    assert logged_rows[0]["challenger_status"] == "ok"
    assert abs(logged_rows[0]["challenger_prob"] - 0.5) < 1e-5


def test_challenger_crash_is_isolated_from_user_response(monkeypatch) -> None:
    logged_rows = _setup_mocked_app(monkeypatch, FailingChallenger())

    with TestClient(serving_app.app) as client:
        resp = client.post("/predict", json=_sample_payload())
        assert resp.status_code == 200
        assert resp.json()["click_probability"] == 0.75

    assert len(logged_rows) == 1
    assert logged_rows[0]["challenger_status"] == "error:RuntimeError"
    assert logged_rows[0]["challenger_prob"] is None


def test_feedback_endpoint_validates_binary_labels(monkeypatch) -> None:
    _setup_mocked_app(monkeypatch, DummyChallenger())

    with TestClient(serving_app.app) as client:
        ok = client.post(
            "/feedback",
            json={"records": [{"request_id": "req-1", "actual_label": 1}]},
        )
        assert ok.status_code == 200
        assert ok.json() == {"updated_rows": 1}

        bad = client.post(
            "/feedback",
            json={"records": [{"request_id": "req-1", "actual_label": 5}]},
        )
        assert bad.status_code == 422