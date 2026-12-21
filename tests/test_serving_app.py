import asyncio
import time

import numpy as np
import pandas as pd
import torch
from fastapi.testclient import TestClient

from src.serving import app as app_module
from src.serving.model_loader import LoadedBundle
from src.training.model import CriteoEmbeddingNet
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, CriteoPreprocessor


class FakeChampionModel:
    def __init__(self, prob: float = 0.72) -> None:
        self.prob = prob

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.array([[1.0 - self.prob, self.prob]], dtype=np.float32)


def _make_sample_features() -> dict:
    return {
        **{col: 1.0 for col in NUM_FEATURES},
        **{col: "cat_a" for col in CAT_FEATURES},
    }


def _make_bundle(with_challenger: bool = True, champ_prob: float = 0.72) -> LoadedBundle:
    df = pd.DataFrame([_make_sample_features(), _make_sample_features()])
    prep = CriteoPreprocessor(hash_buckets=32).fit(df)
    challenger = None
    challenger_version = None
    if with_challenger:
        torch.manual_seed(0)
        challenger = CriteoEmbeddingNet(
            num_numeric=len(NUM_FEATURES),
            num_categorical=len(CAT_FEATURES),
            hash_buckets=32,
            embedding_dim=4,
            hidden_dims=[16],
            dropout=0.1,
        ).eval()
        challenger_version = "2"
    return LoadedBundle(
        preprocessor=prep,
        champion_model=FakeChampionModel(prob=champ_prob),
        champion_version="1",
        challenger_model=challenger,
        challenger_version=challenger_version,
    )


def test_score_challenger_returns_probability_and_latency() -> None:
    bundle = _make_bundle(with_challenger=True)
    df = pd.DataFrame([_make_sample_features()])

    prob, latency_ms = app_module._score_challenger(bundle, df)

    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0
    assert isinstance(latency_ms, float)
    assert latency_ms >= 0.0


def test_run_challenger_and_log_ok(monkeypatch) -> None:
    bundle = _make_bundle(with_challenger=True)
    logged: list[tuple] = []
    monkeypatch.setattr(app_module, "insert_prediction_log", lambda *args: logged.append(args))

    asyncio.run(
        app_module.run_challenger_and_log("req-ok", _make_sample_features(), bundle, 0.72, 4.5)
    )

    assert len(logged) == 1
    req_id, _, champ_v, champ_p, champ_ms, chall_v, chall_p, chall_ms, status = logged[0]
    assert req_id == "req-ok"
    assert champ_v == "1"
    assert champ_p == 0.72
    assert champ_ms == 4.5
    assert chall_v == "2"
    assert 0.0 <= chall_p <= 1.0
    assert chall_ms >= 0.0
    assert status == "ok"


def test_run_challenger_and_log_unavailable(monkeypatch) -> None:
    bundle = _make_bundle(with_challenger=False)
    logged: list[tuple] = []
    monkeypatch.setattr(app_module, "insert_prediction_log", lambda *args: logged.append(args))

    asyncio.run(
        app_module.run_challenger_and_log("req-none", _make_sample_features(), bundle, 0.2, 3.0)
    )

    assert len(logged) == 1
    assert logged[0][5] is None
    assert logged[0][6] is None
    assert logged[0][7] is None
    assert logged[0][8] == "unavailable"


def test_run_challenger_and_log_timeout(monkeypatch) -> None:
    bundle = _make_bundle(with_challenger=True)
    logged: list[tuple] = []

    def slow_scorer(b, df):
        time.sleep(0.15)
        return 0.5, 150.0

    monkeypatch.setattr(app_module, "CHALLENGER_TIMEOUT_SEC", 0.02)
    monkeypatch.setattr(app_module, "_score_challenger", slow_scorer)
    monkeypatch.setattr(app_module, "insert_prediction_log", lambda *args: logged.append(args))

    asyncio.run(
        app_module.run_challenger_and_log("req-timeout", _make_sample_features(), bundle, 0.2, 3.0)
    )

    assert len(logged) == 1
    assert logged[0][6] is None
    assert logged[0][7] is None
    assert logged[0][8] == "timeout"


def test_run_challenger_and_log_error(monkeypatch) -> None:
    bundle = _make_bundle(with_challenger=True)
    logged: list[tuple] = []

    def failing_scorer(b, df):
        raise ValueError("boom")

    monkeypatch.setattr(app_module, "_score_challenger", failing_scorer)
    monkeypatch.setattr(app_module, "insert_prediction_log", lambda *args: logged.append(args))

    asyncio.run(
        app_module.run_challenger_and_log("req-err", _make_sample_features(), bundle, 0.2, 3.0)
    )

    assert len(logged) == 1
    assert logged[0][6] is None
    assert logged[0][7] is None
    assert logged[0][8] == "error:ValueError"


def test_api_health_predict_and_reload(monkeypatch) -> None:
    bundle = _make_bundle(with_challenger=True, champ_prob=0.72)
    logged: list[tuple] = []

    class FakeRegistry:
        def __init__(self) -> None:
            self.load_calls = 0

        @property
        def bundle(self) -> LoadedBundle:
            return bundle

        def load_models(self) -> LoadedBundle:
            self.load_calls += 1
            return bundle

    fake_registry = FakeRegistry()
    monkeypatch.setattr(app_module, "init_db", lambda: None)
    monkeypatch.setattr(app_module, "registry", fake_registry)
    monkeypatch.setattr(app_module, "insert_prediction_log", lambda *args: logged.append(args))

    with TestClient(app_module.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "champion_version": "1",
            "challenger_version": "2",
        }

        pred = client.post("/predict", json=_make_sample_features())
        assert pred.status_code == 200
        body = pred.json()
        assert body["click_probability"] == 0.72
        assert body["predicted_click"] == 1
        assert body["model_version"] == "1"
        assert body["latency_ms"] >= 0.0

        assert len(logged) == 1
        assert logged[0][0] == body["request_id"]
        assert logged[0][5] == "2"
        assert logged[0][8] == "ok"

        reload_resp = client.post("/reload-models")
        assert reload_resp.status_code == 200
        assert reload_resp.json() == {
            "status": "reloaded",
            "champion_version": "1",
            "challenger_version": "2",
        }
        assert fake_registry.load_calls == 2
