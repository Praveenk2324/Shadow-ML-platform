from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset

NUM_FEATURES = [f"I{i}" for i in range(1, 14)]
CAT_FEATURES = [f"C{i}" for i in range(1, 27)]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET_COLUMN = "label"


def stream_criteo_subset(dataset_name: str, n_samples: int) -> pd.DataFrame:
    """Stream a chronological slice of Criteo CTR logs without downloading the full corpus."""
    stream = load_dataset(dataset_name, split="train", streaming=True)
    rows = []
    for idx, row in enumerate(itertools.islice(stream, n_samples), start=1):
        rows.append(row)
        if idx % 100_000 == 0:
            print(f"Streamed {idx:,} / {n_samples:,} rows...")

    if not rows:
        raise RuntimeError(f"No rows returned from dataset '{dataset_name}'.")

    df = pd.DataFrame(rows)
    if TARGET_COLUMN not in df.columns and "click" in df.columns:
        df = df.rename(columns={"click": TARGET_COLUMN})

    df = df.rename[[TARGET_COLUMN]] + ALL_FEATURES].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(np.int64)

    for col in NUM_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    for col in CAT_FEATURES:
        df[col] = (
            df[col]
            .fillna("MISSING")
            .astype(str)
            .replace({"": "MISSING", "None": "MISSING", "nan": "MISSING"})
        )

    return df

def main() -> None:
    with open("configs/params.yaml", 'r', encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["data"]

    raw_dir = Path("data/raw")
    processed_dir = Path("data/processed")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {cfg['n_samples']:,} chronological rows from {cfg['dataset_name']}...")
    df = stream_criteo_subset(cfg["dataset_name"], cfg["n_samples"])
    df.to_parquet(raw_dir / "criteo_chronological.parquet", index=False)

    train_end = cfg["train_rows"]
    val_end = train_end + cfg["val_rows"]

    train_df = df.iloc[:train_end].reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].reset_index(drop=True)
    live_df = df.iloc[val_end:].reset_index(drop=True)

    train_df.to_parquet(processed_dir / "baseline_train.parquet", index=False)
    val_df.to_parquet(processed_dir / "baseline_val.parquet", index=False)
    live_df.to_parquet(processed_dir / "live_stream.parquet", index=False)

    summary = {
        "dataset": cfg["dataset_name"],
        "numeric_features": NUM_FEATURES,
        "categorical_features": CAT_FEATURES,
        "target": TARGET_COLUMN,
        "splits": {
            "baseline_train": {
                "rows": len(train_df),
                "ctr": round(float(train_df[TARGET_COLUMN].mean()), 4),
            },
            "baseline_val": {
                "rows": len(val_df),
                "ctr": round(float(val_df[TARGET_COLUMN].mean()), 4),
            },
            "live_stream": {
                "rows": len(live_df),
                "ctr": round(float(live_df[TARGET_COLUMN].mean()), 4),
            },
        },
        "train_unique_categories": {
            col: int(train_df[col].nunique()) for col in CAT_FEATURES
        },
        "train_numeric_medians": {
            col: round(float(train_df[col].median(skipna=True)), 4)
            for col in NUM_FEATURES
        },
    }
    with open(processed_dir / "schema_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved chronological splits:")
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()