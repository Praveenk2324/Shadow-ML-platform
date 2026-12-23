from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NUM_FEATURES = [f"I{i}" for i in range(1, 14)]
CAT_FEATURES = [f"C{i}" for i in range(1, 27)]
TARGET_COLUMN = "label"


def clean_numeric(df: pd.DataFrame, medians: dict[str, float]) -> np.ndarray:
    cols = []
    for col in NUM_FEATURES:
        arr = pd.to_numeric(df[col], errors="coerce").fillna(medians[col]).to_numpy(dtype=np.float32)
        cols.append(np.log1p(np.maximum(arr, 0.0)))
    return np.column_stack(cols).astype(np.float32)


def fit_preprocessor_state(df: pd.DataFrame, hash_buckets: int) -> dict:
    medians: dict[str, float] = {}
    for col in NUM_FEATURES:
        med = pd.to_numeric(df[col], errors="coerce").median(skipna=True)
        medians[col] = 0.0 if pd.isna(med) else float(med)

    x_num = clean_numeric(df, medians)
    scaler = StandardScaler().fit(x_num)

    n_rows = float(len(df))
    freq_maps: dict[str, dict[str, float]] = {}
    for col in CAT_FEATURES:
        counts = df[col].fillna("MISSING").astype(str).value_counts()
        freq_maps[col] = {str(k): float(v / n_rows) for k, v in counts.items()}

    return {
        "hash_buckets": int(hash_buckets),
        "medians_": medians,
        "freq_maps_": freq_maps,
        "scaler_mean_": scaler.mean_.tolist(),
        "scaler_scale_": scaler.scale_.tolist(),
        "scaler_var_": scaler.var_.tolist(),
        "scaler_n_samples_seen_": int(scaler.n_samples_seen_),
    }


def transform_for_xgb(df: pd.DataFrame, state: dict) -> np.ndarray:
    x_num = clean_numeric(df, state["medians_"])
    freq_maps = state["freq_maps_"]
    cat_cols = [
        np.fromiter(
            (
                freq_maps[col].get(v, 0.0)
                for v in df[col].fillna("MISSING").astype(str).tolist()
            ),
            dtype=np.float32,
            count=len(df),
        )
        for col in CAT_FEATURES
    ]
    return np.hstack([x_num, np.column_stack(cat_cols)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", ""))
    parser.add_argument("--val-dir", default=os.environ.get("SM_CHANNEL_VALIDATION", ""))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "./model_out"))
    parser.add_argument("--hash-buckets", type=int, default=2048)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_path = Path(args.train_dir) / "train.parquet"
    val_path = Path(args.val_dir) / "val.parquet"
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    print(f"Loaded train={len(train_df):,} rows, val={len(val_df):,} rows")

    state = fit_preprocessor_state(train_df, hash_buckets=args.hash_buckets)
    x_train = transform_for_xgb(train_df, state)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    sample_weight = (
        train_df["sample_weight"].to_numpy(dtype=np.float32)
        if "sample_weight" in train_df.columns
        else np.ones(len(train_df), dtype=np.float32)
    )

    x_val = transform_for_xgb(val_df, state)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    model = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        tree_method="hist",
        eval_metric="logloss",
        random_state=args.random_state,
        n_jobs=-1,
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=sample_weight,
        eval_set=[(x_val, y_val)],
        verbose=50,
    )

    val_probs = model.predict_proba(x_val)[:, 1]
    val_auc = float(roc_auc_score(y_val, val_probs))
    val_logloss = float(log_loss(y_val, val_probs))

    model.save_model(str(model_dir / "xgb_model.json"))
    with open(model_dir / "preprocessor_state.json", "w", encoding="utf-8") as f:
        json.dump(state, f)

    metrics = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_roc_auc": round(val_auc, 6),
        "val_log_loss": round(val_logloss, 6),
    }
    with open(model_dir / "train_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Training complete | Val AUC: {val_auc:.4f} | Val LogLoss: {val_logloss:.4f}")


if __name__ == "__main__":
    main()