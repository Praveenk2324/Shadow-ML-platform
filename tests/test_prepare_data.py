import numpy as np
import pytest

from src.data.prepare_data import (
    ALL_FEATURES,
    CAT_FEATURES,
    NUM_FEATURES,
    TARGET_COLUMN,
    stream_criteo_subset,
)


def test_stream_criteo_subset_normalizes_columns_and_types(monkeypatch) -> None:
    sample_rows = [
        {
            "click": 1,
            **{col: str(i) for i, col in enumerate(NUM_FEATURES)},
            **{col: f"v_{col}" for col in CAT_FEATURES},
        },
        {
            "click": 0,
            **{col: "not_a_number" for col in NUM_FEATURES},
            **{col: None for col in CAT_FEATURES},
        },
        {
            "click": 1,
            **{col: 2.5 for col in NUM_FEATURES},
            **{col: "" for col in CAT_FEATURES},
        },
        {
            "click": 0,
            **{col: None for col in NUM_FEATURES},
            **{col: "nan" for col in CAT_FEATURES},
        },
        {
            "click": 1,
            **{col: 7 for col in NUM_FEATURES},
            **{col: "None" for col in CAT_FEATURES},
        },
    ]

    monkeypatch.setattr(
        "src.data.prepare_data.load_dataset",
        lambda name, split, streaming: iter(sample_rows),
    )

    df = stream_criteo_subset("dummy/dataset", n_samples=3)

    assert list(df.columns) == [TARGET_COLUMN] + ALL_FEATURES
    assert len(df) == 3
    assert df[TARGET_COLUMN].dtype == np.int64
    assert df[TARGET_COLUMN].tolist() == [1, 0, 1]

    for col in NUM_FEATURES:
        assert df[col].dtype == np.float32
    assert np.isnan(df.loc[1, "I1"])
    assert df.loc[2, "I1"] == pytest.approx(2.5)

    for col in CAT_FEATURES:
        assert df.loc[0, col] == f"v_{col}"
        assert df.loc[1, col] == "MISSING"
        assert df.loc[2, col] == "MISSING"


def test_stream_criteo_subset_normalizes_string_none_and_nan(monkeypatch) -> None:
    sample_rows = [
        {
            "label": 0,
            **{col: 1.0 for col in NUM_FEATURES},
            **{col: "None" if i % 2 == 0 else "nan" for i, col in enumerate(CAT_FEATURES)},
        }
    ]

    monkeypatch.setattr(
        "src.data.prepare_data.load_dataset",
        lambda name, split, streaming: iter(sample_rows),
    )

    df = stream_criteo_subset("dummy/dataset", n_samples=1)

    assert df.loc[0, TARGET_COLUMN] == 0
    assert all(df.loc[0, col] == "MISSING" for col in CAT_FEATURES)


def test_stream_criteo_subset_raises_on_empty_stream(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.data.prepare_data.load_dataset",
        lambda name, split, streaming: iter([]),
    )

    with pytest.raises(RuntimeError, match="No rows returned"):
        stream_criteo_subset("empty/dataset", n_samples=5)
