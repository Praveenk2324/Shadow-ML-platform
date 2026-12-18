import numpy as np
import pandas as pd
import pytest

from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, CriteoPreprocessor


def make_sample_df(n_rows: int = 20, seed: int = 42, unseen_cats: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for col in NUM_FEATURES:
        vals = rng.exponential(scale=10.0, size=n_rows).astype(np.float32)
        vals[0] = np.nan
        vals[1] = -5.0
        data[col] = vals
    for idx, col in enumerate(CAT_FEATURES):
        prefix = "unseen" if unseen_cats else f"cat{idx}"
        vals = [f"{prefix}_{i % 4}" for i in range(n_rows)]
        vals[0] = None
        data[col] = vals
    return pd.DataFrame(data)


@pytest.fixture
def fitted_preprocessor() -> CriteoPreprocessor:
    train_df = make_sample_df(n_rows=50, seed=42)
    return CriteoPreprocessor(hash_buckets=128).fit(train_df)


def test_xgb_transform_handles_nans_negatives_and_oov(fitted_preprocessor: CriteoPreprocessor) -> None:
    val_df = make_sample_df(n_rows=10, seed=99, unseen_cats=True)
    x_xgb = fitted_preprocessor.transform_for_xgb(val_df)

    assert x_xgb.shape == (10, 39)
    assert x_xgb.dtype == np.float32
    assert not np.isnan(x_xgb).any()
    assert np.all(x_xgb[1:, 13:] == 0.0)


def test_nn_transform_shapes_bounds_and_determinism(fitted_preprocessor: CriteoPreprocessor) -> None:
    val_df = make_sample_df(n_rows=12, seed=7, unseen_cats=True)
    x_num_1, x_cat_1 = fitted_preprocessor.transform_for_nn(val_df)
    x_num_2, x_cat_2 = fitted_preprocessor.transform_for_nn(val_df)

    assert x_num_1.shape == (12, 13)
    assert x_num_1.dtype == np.float32
    assert not np.isnan(x_num_1).any()

    assert x_cat_1.shape == (12, 26)
    assert x_cat_1.dtype == np.int64
    assert x_cat_1.min() >= 0
    assert x_cat_1.max() < 128
    assert np.array_equal(x_cat_1, x_cat_2)
    assert np.allclose(x_num_1, x_num_2)


def test_save_load_and_single_row_serving_parity(
    fitted_preprocessor: CriteoPreprocessor, tmp_path
) -> None:
    val_df = make_sample_df(n_rows=5, seed=123)
    batch_xgb = fitted_preprocessor.transform_for_xgb(val_df)
    batch_num, batch_cat = fitted_preprocessor.transform_for_nn(val_df)

    artifact_path = tmp_path / "preprocessor.joblib"
    fitted_preprocessor.save(artifact_path)
    reloaded = CriteoPreprocessor.load(artifact_path)

    single_row = val_df.iloc[[2]]
    single_xgb = reloaded.transform_for_xgb(single_row)
    single_num, single_cat = reloaded.transform_for_nn(single_row)

    assert np.allclose(single_xgb, batch_xgb[2:3])
    assert np.allclose(single_num, batch_num[2:3])
    assert np.array_equal(single_cat, batch_cat[2:3])