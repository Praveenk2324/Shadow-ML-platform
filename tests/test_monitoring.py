from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitoring.replay_traffic import apply_synthetic_drift
from src.monitoring.run_drift_check import compute_online_metrics, compute_psi
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES


def test_psi_distinguishes_stable_vs_drifted_distributions() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=5000)
    stable = rng.normal(loc=10.0, scale=2.0, size=5000)
    drifted = rng.normal(loc=16.0, scale=3.0, size=5000)

    assert compute_psi(ref, stable) < 0.05
    assert compute_psi(ref, drifted) > 0.25


def test_synthetic_drift_shifts_numeric_and_injects_oov_categories() -> None:
    data = {col: np.ones(100, dtype=np.float32) for col in NUM_FEATURES}
    data.update({col: ["known_hash"] * 100 for col in CAT_FEATURES})
    df = pd.DataFrame(data)

    drifted = apply_synthetic_drift(df, seed=42)
    assert drifted["I1"].mean() > df["I1"].mean() + 20.0
    assert (drifted["C1"] == "DRIFT_UNSEEN_C1_9999").mean() > 0.4


def test_compute_online_metrics_returns_auc_and_logloss() -> None:
    logs_df = pd.DataFrame(
        {
            "actual_label": [0, 1] * 20,
            "champion_prob": [0.1, 0.9] * 20,
            "challenger_prob": [0.2, 0.8] * 20,
            "challenger_status": ["ok"] * 40,
        }
    )
    metrics = compute_online_metrics(logs_df)
    assert metrics["labeled_rows"] == 40
    assert metrics["champion_auc"] == 1.0
    assert metrics["challenger_auc"] == 1.0
    assert metrics["champion_logloss"] < metrics["challenger_logloss"]