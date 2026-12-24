import json

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from src.retraining import orchestrate
from src.retraining.sagemaker_src import train as sm_train
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, TARGET_COLUMN


def _make_labeled_df(n_rows: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {TARGET_COLUMN: np.array([i % 2 for i in range(n_rows)], dtype=np.int64)}
    for c in NUM_FEATURES:
        vals = rng.exponential(scale=5.0, size=n_rows).astype(np.float32)
        vals[0] = np.nan
        vals[1] = -3.0
        data[c] = vals
    for c in CAT_FEATURES:
        vals = [f"{c}_{i % 4}" for i in range(n_rows)]
        vals[0] = None
        data[c] = vals
    return pd.DataFrame(data)


def test_sagemaker_clean_numeric_applies_log1p_clipping_and_median_fill() -> None:
    df = pd.DataFrame(
        {
            **{c: [np.nan, -10.0, 0.0, np.e - 1.0] for c in NUM_FEATURES},
        }
    )
    medians = {c: 0.0 for c in NUM_FEATURES}

    arr = sm_train.clean_numeric(df, medians)

    assert arr.shape == (4, len(NUM_FEATURES))
    assert arr.dtype == np.float32
    assert np.allclose(arr[0], 0.0)
    assert np.allclose(arr[1], 0.0)
    assert np.allclose(arr[2], 0.0)
    assert np.allclose(arr[3], 1.0, atol=1e-5)


def test_sagemaker_fit_and_transform_for_xgb_oov_handling() -> None:
    train_df = _make_labeled_df(30, seed=1)
    state = sm_train.fit_preprocessor_state(train_df, hash_buckets=64)

    assert state["hash_buckets"] == 64
    assert len(state["medians_"]) == len(NUM_FEATURES)
    assert len(state["freq_maps_"]) == len(CAT_FEATURES)
    assert state["scaler_n_samples_seen_"] == 30

    oov_df = _make_labeled_df(5, seed=2)
    for c in CAT_FEATURES:
        oov_df[c] = "NEVER_SEEN"

    x = sm_train.transform_for_xgb(oov_df, state)

    assert x.shape == (5, 39)
    assert x.dtype == np.float32
    assert not np.isnan(x).any()
    assert np.all(x[:, 13:] == 0.0)


def test_reconstruct_artifacts_round_trips_model_and_preprocessor(tmp_path) -> None:
    df = _make_labeled_df(40, seed=9)
    state = sm_train.fit_preprocessor_state(df, hash_buckets=128)
    x = sm_train.transform_for_xgb(df, state)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    model = XGBClassifier(n_estimators=5, max_depth=2, random_state=42, n_jobs=1)
    model.fit(x, y)

    model.save_model(str(tmp_path / "xgb_model.json"))
    (tmp_path / "preprocessor_state.json").write_text(json.dumps(state), encoding="utf-8")

    reloaded_model, reloaded_prep = orchestrate.reconstruct_artifacts(tmp_path)

    assert reloaded_prep.hash_buckets == 128
    assert reloaded_prep.scaler_.n_features_in_ == len(NUM_FEATURES)
    assert list(reloaded_model.classes_) == [0, 1]

    metrics = orchestrate.evaluate_model(reloaded_model, reloaded_prep, df, benchmark_latency=True)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert metrics["log_loss"] >= 0.0
    assert metrics["p95_ms"] >= 0.0


def test_build_retraining_datasets_raises_when_not_enough_labeled_rows(monkeypatch) -> None:
    monkeypatch.setattr(orchestrate, "fetch_labeled_predictions", lambda: [{"actual_label": 1}] * 5)

    with pytest.raises(RuntimeError, match="need at least 20"):
        orchestrate.build_retraining_datasets(
            baseline_window_rows=50,
            min_labeled_rows=20,
            live_sample_weight=10.0,
        )


def test_build_retraining_datasets_weights_live_and_splits_holdout(monkeypatch) -> None:
    base_train = _make_labeled_df(30, seed=1)
    base_val = _make_labeled_df(20, seed=2)

    live_rows = []
    for i in range(25):
        feats = {**{c: float(i) for c in NUM_FEATURES}, **{c: f"live_{i}" for c in CAT_FEATURES}}
        live_rows.append({"request_id": f"r{i}", "features": feats, "actual_label": i % 2})

    monkeypatch.setattr(orchestrate, "fetch_labeled_predictions", lambda: live_rows)

    def fake_read_parquet(path):
        return base_train.copy() if "baseline_train" in str(path) else base_val.copy()

    monkeypatch.setattr(orchestrate.pd, "read_parquet", fake_read_parquet)

    combined, val_eval, live_holdout = orchestrate.build_retraining_datasets(
        baseline_window_rows=15,
        min_labeled_rows=10,
        live_sample_weight=25.0,
    )

    assert len(live_holdout) == 5
    assert live_holdout[TARGET_COLUMN].nunique() == 2
    assert len(combined) == 15 + 20
    assert (combined["sample_weight"].iloc[:15] == 1.0).all()
    assert (combined["sample_weight"].iloc[15:] == 25.0).all()
    assert len(val_eval) == 20


def test_build_retraining_datasets_raises_on_single_class_holdout(monkeypatch) -> None:
    live_rows = []
    for i in range(20):
        feats = {**{c: 1.0 for c in NUM_FEATURES}, **{c: "a" for c in CAT_FEATURES}}
        # Last 4 rows (holdout = 20%) are all class 1
        label = 1 if i >= 16 else (i % 2)
        live_rows.append({"request_id": f"r{i}", "features": feats, "actual_label": label})

    monkeypatch.setattr(orchestrate, "fetch_labeled_predictions", lambda: live_rows)

    with pytest.raises(RuntimeError, match="both classes"):
        orchestrate.build_retraining_datasets(
            baseline_window_rows=10,
            min_labeled_rows=10,
            live_sample_weight=5.0,
        )
