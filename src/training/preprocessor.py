from __future__ import annotations

import zlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUM_FEATURES = [f"I{i}" for i in range(1, 14)]
CAT_FEATURES = [f"C{i}" for i in range(1, 27)]
TARGET_COLUMN = "label"

class CriteoPreprocessor:
    def __init__(self, hash_buckets: int = 2048) -> None:
        self.hash_buckets = hash_buckets
        self.medians_: dict[str, float] = {}
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.scaler_ = StandardScaler()

    def _clean_numeric(self, df: pd.DataFrame) -> np.ndarray:
        num_df = df[NUM_FEATURES].copy()

        for col in NUM_FEATURES:
            num_df[col] = pd.to_numeric(
                num_df[col], 
                errors="coerce"
            ).fillna(self.medians_[col])

        return np.maximum(num_df.to_numpy(dtype=np.float32), 0.0)

    def fit(self, df: pd.DataFrame) -> CriteoPreprocessor:
        for col in NUM_FEATURES:
            median_val = pd.to_numeric(df[col], errors="coerce").median(skipna=True)
            self.medians_[col] = 0.0 if pd.isna(median_val) else float(median_val)

        num_clean = self._clean_numeric(df)
        self.scaler_.fit(num_clean)

        n_rows = float(len(df))
        for col in CAT_FEATURES:
            counts = df[col].fillna("MISSING").astype(str).value_counts()
            self.freq_maps_[col] = (counts / n_rows).to_dict()

        return self

    def transform_numeric(self, df: pd.DataFrame) -> np.ndarray:
        num_clean = self._clean_numeric(df)
        return self.scaler_.transform(num_clean).astype(np.float32)

    def transform_for_xgb(self, df: pd.DataFrame) -> np.ndarray:
        x_num = self._clean_numeric(df)
        cat_cols = [
            np.fromiter(
                (
                    self.freq_maps_[col].get(v, 0.0)
                    for v in df[col].fillna("MISSING").astype(str).tolist()
                ),
                dtype=np.float32,
                count=len(df),
            )
            for col in CAT_FEATURES
        ]
        return np.hstack([x_num, np.column_stack(cat_cols)])

    def transform_for_nn(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x_num = self.transform_numeric(df)
        cat_cols = []
        for col in CAT_FEATURES:
            series = df[col].fillna("MISSING").astype(str)
            hash_map = {
                val: zlib.crc32(val.encode("utf-8")) % self.hash_buckets
                for val in series.unique()
            }
            cat_cols.append(series.map(hash_map).to_numpy(dtype=np.int64))
        return x_num, np.column_stack(cat_cols)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> CriteoPreprocessor:
        return joblib.load(path)