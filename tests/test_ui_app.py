import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, TARGET_COLUMN
from src.ui import app as ui_app
from src.ui import data_service


def _make_split_df(n_rows: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {TARGET_COLUMN: np.array([i % 2 for i in range(n_rows)], dtype=np.int64)}
    for c in NUM_FEATURES:
        data[c] = rng.uniform(0.0, 10.0, size=n_rows).astype(np.float32)
    for c in CAT_FEATURES:
        data[c] = [f"{c}_{i % 5}" for i in range(n_rows)]
    return pd.DataFrame(data)


@pytest.fixture
def patched_data_cache(monkeypatch) -> data_service.DataCache:
    fake_cache = data_service.DataCache()
    splits = {
        "baseline_train": _make_split_df(120, seed=1),
        "baseline_val": _make_split_df(60, seed=2),
        "live_stream": _make_split_df(80, seed=3),
    }
    monkeypatch.setattr(fake_cache, "get_split", lambda name: splits[name])
    monkeypatch.setattr(data_service, "SPLIT_FILES", {k: data_service.PARAMS_PATH for k in splits})
    monkeypatch.setattr(ui_app, "cache", fake_cache)
    monkeypatch.setattr(data_service, "cache", fake_cache)
    return fake_cache


def test_safe_float_sanitizes_nan_inf_and_invalid() -> None:
    assert data_service._safe_float(float("nan")) is None
    assert data_service._safe_float(float("inf")) is None
    assert data_service._safe_float("not-a-number") is None
    assert data_service._safe_float(3.14159, digits=2) == 3.14


def test_ui_serves_static_index_and_assets() -> None:
    client = TestClient(ui_app.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "SHADOW" in resp.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/charts.js").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_ui_data_endpoints_with_mocked_cache(patched_data_cache) -> None:
    client = TestClient(ui_app.app)

    tl = client.get("/api/data/timeline?bins_per_split=8")
    assert tl.status_code == 200
    assert tl.json()["total_rows"] == 260

    feats = client.get("/api/data/features")
    assert feats.status_code == 200
    assert len(feats.json()["numeric"]) == 13
    assert len(feats.json()["categorical"]) == 26

    num = client.get("/api/data/feature/I1?bins=10")
    assert num.status_code == 200
    assert num.json()["type"] == "numeric"
    assert len(num.json()["bins"]) == 10

    cat = client.get("/api/data/feature/C1?top_k=5")
    assert cat.status_code == 200
    assert cat.json()["type"] == "categorical"
    assert len(cat.json()["top_k"]) <= 5

    assert client.get("/api/data/feature/INVALID").status_code == 404

    sample = client.get("/api/data/sample?split=live_stream&limit=10&label=1")
    assert sample.status_code == 200
    assert all(r["label"] == 1 for r in sample.json()["rows"])


def test_ui_drift_simulate_natural_vs_injected(patched_data_cache) -> None:
    client = TestClient(ui_app.app)

    nat = client.post("/api/drift/simulate", json={"mode": "natural", "intensity": 0.0, "window_size": 100})
    assert nat.status_code == 200
    nat_body = nat.json()
    assert nat_body["mode"] == "natural"
    assert nat_body["max_psi"] < 0.5

    drf = client.post("/api/drift/simulate", json={"mode": "drift", "intensity": 1.0, "window_size": 100})
    assert drf.status_code == 200
    drf_body = drf.json()
    assert drf_body["mode"] == "drift"
    assert drf_body["drift_detected"] is True
    assert drf_body["drifted_numeric_count"] >= 5
    assert drf_body["max_psi"] > nat_body["max_psi"]


def test_ui_report_endpoint_blocks_path_traversal(tmp_path, monkeypatch) -> None:
    report_file = tmp_path / "drift_report_test.html"
    report_file.write_text("<html>ok</html>", encoding="utf-8")
    monkeypatch.setattr(ui_app, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(data_service, "REPORTS_DIR", tmp_path)

    client = TestClient(ui_app.app)
    ok = client.get("/api/reports/drift_report_test.html")
    assert ok.status_code == 200
    assert "<html>ok</html>" in ok.text

    assert client.get("/api/reports/missing.html").status_code == 404
    assert client.get("/api/reports/notes.txt").status_code == 400
    assert client.get("/api/reports/..%5Csecret.html").status_code in (400, 404)


def test_ui_arena_preset_and_action_validation(patched_data_cache, monkeypatch) -> None:
    client = TestClient(ui_app.app)

    pos = client.get("/api/arena/preset?preset=positive")
    assert pos.status_code == 200
    assert pos.json()["label"] == 1

    drf = client.get("/api/arena/preset?preset=drift")
    assert drf.status_code == 200
    assert drf.json()["features"]["C1"] == "DRIFT_UNSEEN_C1_9999"

    assert client.get("/api/arena/preset?preset=bogus").status_code == 400
    assert client.post("/api/actions/run", json={"action_id": "rm_rf_root"}).status_code == 400
    assert client.get("/api/actions/jobs/nonexistent").status_code == 404

    fake_pred = {"request_id": "abc", "champion": {"prob": 0.6}, "challenger": {"prob": 0.5}}
    monkeypatch.setattr(ui_app.shadow_engine, "predict", lambda *a, **kw: fake_pred)
    resp = client.post("/api/arena/predict", json={"features": pos.json()["features"], "label": 1})
    assert resp.status_code == 200
    assert resp.json()["request_id"] == "abc"


def test_ui_system_and_overview_endpoints(monkeypatch) -> None:
    monkeypatch.setattr(
        data_service,
        "check_postgres_status",
        lambda fetch_rows=False: {"connected": False, "prediction_logs_count": 0, "drift_reports_count": 0},
    )
    monkeypatch.setattr(
        data_service,
        "check_fastapi_health",
        lambda: {"online": False, "url": "http://127.0.0.1:8000"},
    )
    client = TestClient(ui_app.app)

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert "services" in ov.json()
    assert "diagnostics" in ov.json()

    syscfg = client.get("/api/system")
    assert syscfg.status_code == 200
    assert "actions" in syscfg.json()
    assert "run_tests" in syscfg.json()["actions"]
