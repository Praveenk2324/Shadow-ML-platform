import numpy as np
import pandas as pd
import pytest

from src.monitoring.replay_traffic import apply_synthetic_drift, row_to_payload
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, TARGET_COLUMN


def _make_df(n_rows: int = 200) -> pd.DataFrame:
    data = {TARGET_COLUMN: [i % 2 for i in range(n_rows)]}
    for c in NUM_FEATURES:
        data[c] = np.linspace(0.0, 2.0, n_rows, dtype=np.float32)
    for c in CAT_FEATURES:
        data[c] = [f"{c}_{i % 3}" for i in range(n_rows)]
    return pd.DataFrame(data)


def test_row_to_payload_converts_nans_and_types() -> None:
    row_data = {
        **{c: 1.5 for c in NUM_FEATURES},
        **{c: "cat_v" for c in CAT_FEATURES},
    }
    row_data["I1"] = np.nan
    row_data["C1"] = np.nan
    series = pd.Series(row_data)

    payload = row_to_payload(series)

    assert set(payload.keys()) == set(NUM_FEATURES + CAT_FEATURES)
    assert payload["I1"] is None
    assert payload["I2"] == pytest.approx(1.5)
    assert isinstance(payload["I2"], float)
    assert payload["C1"] == "MISSING"
    assert payload["C2"] == "cat_v"


def test_apply_synthetic_drift_shifts_target_columns_and_preserves_others() -> None:
    base = _make_df(200)
    drifted = apply_synthetic_drift(base, seed=42)

    assert drifted.shape == base.shape
    # Does not mutate input frame
    assert base["I1"].max() == pytest.approx(2.0)

    for col in ["I1", "I2", "I3", "I4", "I5"]:
        assert drifted[col].dtype == np.float32
        assert drifted[col].mean() > base[col].mean() + 25.0

    for col in ["I6", "I7", "I13"]:
        assert np.allclose(drifted[col].to_numpy(), base[col].to_numpy())

    for col in ["C1", "C2", "C3", "C4", "C5"]:
        unseen_rate = (drifted[col] == f"DRIFT_UNSEEN_{col}_9999").mean()
        assert 0.45 <= unseen_rate <= 0.85

    for col in ["C6", "C26"]:
        assert (drifted[col] == base[col]).all()


def test_apply_synthetic_drift_is_deterministic_for_same_seed() -> None:
    base = _make_df(50)
    d1 = apply_synthetic_drift(base, seed=123)
    d2 = apply_synthetic_drift(base, seed=123)

    pd.testing.assert_frame_equal(d1, d2)
