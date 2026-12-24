import numpy as np
import pandas as pd
import pytest

from src.monitoring.run_drift_check import (
    compute_online_metrics,
    compute_psi,
    prepare_feature_frame,
)
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES


def test_compute_psi_identical_distributions_near_zero() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=2000)

    psi = compute_psi(ref, ref.copy(), n_bins=10)

    assert psi == pytest.approx(0.0, abs=1e-6)


def test_compute_psi_detects_large_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=2000)
    cur = rng.normal(loc=5.0, scale=1.0, size=2000)

    psi = compute_psi(ref, cur, n_bins=10)

    assert psi > 1.0


def test_compute_psi_handles_empty_nans_and_constant_arrays() -> None:
    assert compute_psi(np.array([]), np.array([1.0, 2.0])) == 0.0
    assert compute_psi(np.array([np.nan, np.nan]), np.array([1.0, 2.0])) == 0.0
    assert compute_psi(np.full(50, 3.0), np.full(50, 3.0)) == 0.0


def test_compute_psi_ignores_nans_in_valid_arrays() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=500)
    cur = np.concatenate([ref, np.array([np.nan, np.nan])])

    psi = compute_psi(ref, cur)

    assert psi == pytest.approx(0.0, abs=1e-6)


def test_prepare_feature_frame_casts_numeric_and_fills_categorical() -> None:
    raw = pd.DataFrame(
        [
            {**{c: "3.5" for c in NUM_FEATURES}, **{c: None for c in CAT_FEATURES}},
            {**{c: "bad" for c in NUM_FEATURES}, **{c: 123 for c in CAT_FEATURES}},
        ]
    )

    out = prepare_feature_frame(raw)

    assert list(out.columns) == NUM_FEATURES + CAT_FEATURES
    assert out["I1"].dtype == np.float64
    assert out.loc[0, "I1"] == pytest.approx(3.5)
    assert np.isnan(out.loc[1, "I1"])
    assert out.loc[0, "C1"] == "MISSING"
    # pandas coerces [None, 123] to float64 before .astype(str)
    assert out.loc[1, "C1"] == "123.0"


def test_compute_online_metrics_insufficient_labels_or_single_class() -> None:
    few_rows = pd.DataFrame(
        {
            "actual_label": [0, 1] * 5,
            "champion_prob": [0.2, 0.8] * 5,
            "challenger_prob": [0.3, 0.7] * 5,
            "challenger_status": ["ok"] * 10,
        }
    )
    assert compute_online_metrics(few_rows) == {"labeled_rows": 10, "status": "insufficient_labels"}

    single_class = pd.DataFrame(
        {
            "actual_label": [1] * 30,
            "champion_prob": [0.8] * 30,
            "challenger_prob": [0.7] * 30,
            "challenger_status": ["ok"] * 30,
        }
    )
    assert compute_online_metrics(single_class) == {"labeled_rows": 30, "status": "insufficient_labels"}


def test_compute_online_metrics_returns_champion_and_challenger_scores() -> None:
    n = 40
    y = np.array([0, 1] * (n // 2))
    df = pd.DataFrame(
        {
            "actual_label": y,
            "champion_prob": np.where(y == 1, 0.85, 0.15),
            "challenger_prob": np.where(y == 1, 0.75, 0.25),
            "challenger_status": ["ok"] * n,
        }
    )

    metrics = compute_online_metrics(df)

    assert metrics["labeled_rows"] == 40
    assert metrics["live_ctr"] == pytest.approx(0.5)
    assert metrics["champion_auc"] == pytest.approx(1.0)
    assert metrics["challenger_auc"] == pytest.approx(1.0)
    assert metrics["champion_logloss"] < metrics["challenger_logloss"]


def test_compute_online_metrics_omits_challenger_when_unavailable() -> None:
    y = np.array([0, 1] * 15)
    df = pd.DataFrame(
        {
            "actual_label": y,
            "champion_prob": np.where(y == 1, 0.8, 0.2),
            "challenger_prob": [None] * 30,
            "challenger_status": ["timeout"] * 30,
        }
    )

    metrics = compute_online_metrics(df)

    assert "champion_auc" in metrics
    assert "challenger_auc" not in metrics
    assert "challenger_logloss" not in metrics
