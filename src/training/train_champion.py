from __future__ import annotations

import time
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import yaml

from mlflow.tracking import MlflowClient
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

from src.training.preprocessor import CriteoPreprocessor, TARGET_COLUMN

def benchmark_p95_latency_ms(model: XGBClassifier, x_val: np.ndarray, n_runs:int = 200) -> float:
    latencies = []
    for i in range(min(n_runs, len(x_val))):
        row = x_val[i: i + 1]
        start = time.perf_counter()
        model.predict_proba(row)
        latencies.append((time.perf_counter() - start) * 1000.0)

    return float(np.percentile(latencies, 95))

def main() -> None:
    with open("configs/params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    mlflow_cfg = cfg["mlflow"]
    xgb_cfg = cfg["training"]["xgboost"]
    seed = cfg["training"]["random_state"]

    train_df = pd.read_parquet(r"data/processed/baseline_train.parquet")
    val_df = pd.read_parquet(r"data/processed/baseline_val.parquet")

    preprocessor = CriteoPreprocessor(hash_buckets=data_cfg["hash_buckets"]).fit(train_df)
    preprocessor_path = Path("artifacts/preprocessor.joblib")
    preprocessor.save(preprocessor_path)

    x_train = preprocessor.transform_for_xgb(train_df)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    x_val = preprocessor.transform_for_xgb(val_df)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="xgboost-champion-baseline") as run:
        model = XGBClassifier(
            n_estimators=xgb_cfg["n_estimators"],
            max_depth=xgb_cfg["max_depth"],
            learning_rate=xgb_cfg["learning_rate"],
            subsample=xgb_cfg["subsample"],
            colsample_bytree=xgb_cfg["colsample_bytree"],
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=50)

        val_probs = model.predict_proba(x_val)[:, 1]
        val_auc = float(roc_auc_score(y_val, val_probs))
        val_logloss = float(log_loss(y_val, val_probs))
        p95_ms = benchmark_p95_latency_ms(model, x_val)

        mlflow.log_params(
            {
                "model_family": "xgboost",
                "hash_buckets": data_cfg["hash_buckets"],
                **xgb_cfg,
            }
        )
        mlflow.log_metrics(
            {
                "val_roc_auc": val_auc,
                "val_log_loss": val_logloss,
                "single_row_p95_ms": p95_ms,
            }
        )

        mlflow.log_artifact(str(preprocessor_path), artifact_path="preprocessor")
        model_info = mlflow.xgboost.log_model(model, artifact_path="model")

        model_name = mlflow_cfg["registered_model_name"]
        mv = mlflow.register_model(model_info.model_uri, model_name)
        client = MlflowClient()
        client.set_registered_model_alias(model_name, "champion", mv.version)

        print(
            f"Champion registered (v{mv.version}) | "
            f"ROC-AUC: {val_auc:.4f} | LogLoss: {val_logloss:.4f} | p95: {p95_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()