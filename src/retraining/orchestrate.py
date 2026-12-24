from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import httpx
import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

from src.serving.db import fetch_labeled_predictions, fetch_latest_drift_report

from src.training.preprocessor import (
    CAT_FEATURES,
    NUM_FEATURES,
    TARGET_COLUMN,
    CriteoPreprocessor,
)

def build_retraining_datasets(
    baseline_window_rows: int,
    min_labeled_rows: int,
    live_sample_weight: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    labeled_rows = fetch_labeled_predictions()
    if len(labeled_rows) < min_labeled_rows:
        raise RuntimeError(
            f"Found {len(labeled_rows)} labeled rows in prediction_logs; "
            f"need at least {min_labeled_rows}."
        )

    logs_df = pd.DataFrame(labeled_rows)
    live_features = pd.json_normalize(logs_df["features"])
    live_df = pd.DataFrame(index=logs_df.index)
    live_df[TARGET_COLUMN] = logs_df["actual_label"].astype(np.int64)
    for col in NUM_FEATURES:
        live_df[col] = pd.to_numeric(live_features[col], errors="coerce").astype(np.float32)
    for col in CAT_FEATURES:
        live_df[col] = live_features[col].fillna("MISSING").astype(str)

    split_idx = max(int(len(live_df) * 0.8), 1)
    live_train = live_df.iloc[:split_idx].copy()
    live_holdout = live_df.iloc[split_idx:].copy()
    if live_holdout[TARGET_COLUMN].nunique() < 2:
        raise RuntimeError("Live holdout split needs both classes (0 and 1) to evaluate.")

    base_train = pd.read_parquet("data/processed/baseline_train.parquet")
    base_train = base_train.tail(min(baseline_window_rows, len(base_train))).copy()
    base_train["sample_weight"] = np.float32(1.0)
    live_train["sample_weight"] = np.float32(live_sample_weight)

    combined_train = pd.concat([base_train, live_train], ignore_index=True)

    base_val = pd.read_parquet("data/processed/baseline_val.parquet")
    base_val_eval = base_val.sample(n=min(10000, len(base_val)), random_state=42).reset_index(
        drop=True
    )

    return combined_train, base_val_eval, live_holdout.reset_index(drop=True)

def reconstruct_artifacts(model_dir: Path) -> tuple[XGBClassifier, CriteoPreprocessor]:
    with open(model_dir / "preprocessor_state.json", "r", encoding="utf-8") as f:
        state = json.load(f)

    prep = CriteoPreprocessor(hash_buckets=int(state["hash_buckets"]))
    prep.medians_ = {k: float(v) for k, v in state["medians_"].items()}
    prep.freq_maps_ = state["freq_maps_"]
    prep.scaler_.mean_ = np.array(state["scaler_mean_"], dtype=np.float64)
    prep.scaler_.scale_ = np.array(state["scaler_scale_"], dtype=np.float64)
    prep.scaler_.var_ = np.array(state["scaler_var_"], dtype=np.float64)
    prep.scaler_.n_samples_seen_ = int(state["scaler_n_samples_seen_"])
    prep.scaler_.n_features_in_ = len(NUM_FEATURES)

    model = XGBClassifier()
    model.load_model(str(model_dir / "xgb_model.json"))
    if not hasattr(model, "classes_"):
        model.classes_ = np.array([0, 1], dtype=np.int64)
    model.set_params(n_jobs=1)
    return model, prep

def evaluate_model(
    model: XGBClassifier,
    prep: CriteoPreprocessor,
    df: pd.DataFrame,
    benchmark_latency: bool = False,
) -> dict[str, float]:
    x = prep.transform_for_xgb(df)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    probs = np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
    result = {
        "roc_auc": float(roc_auc_score(y, probs)),
        "log_loss": float(log_loss(y, probs)),
    }
    if benchmark_latency:
        latencies = []
        n_runs = min(150, len(df))
        for i in range(n_runs):
            row_df = df.iloc[[i]]
            start = time.perf_counter()
            x_row = prep.transform_for_xgb(row_df)
            model.predict_proba(x_row)
            latencies.append((time.perf_counter() - start) * 1000.0)
        result["p95_ms"] = float(np.percentile(latencies, 95))
    return result

def run_local_training(
    train_dir: Path,
    val_dir: Path,
    model_dir: Path,
    hyperparams: dict[str, Any],
) -> Path:
    cmd = [
        sys.executable,
        "src/retraining/sagemaker_src/train.py",
        "--train-dir",
        str(train_dir),
        "--val-dir",
        str(val_dir),
        "--model-dir",
        str(model_dir),
    ]
    for key, val in hyperparams.items():
        cmd.extend([f"--{key}", str(val)])

    print("Running local retraining subprocess...")
    subprocess.run(cmd, check=True)
    return model_dir

def run_sagemaker_training(
    train_path: Path,
    val_path: Path,
    extract_dir: Path,
    retrain_cfg: dict[str, Any],
    hyperparams: dict[str, Any],
) -> tuple[Path, str]:
    import sagemaker
    from sagemaker.xgboost.estimator import XGBoost

    role_arn = os.getenv("SAGEMAKER_ROLE_ARN") or retrain_cfg.get("sagemaker_role_arn", "")
    if not role_arn:
        raise RuntimeError(
            "Missing SageMaker execution role ARN. Set SAGEMAKER_ROLE_ARN env var "
            "or retraining.sagemaker_role_arn in configs/params.yaml."
        )

    region = retrain_cfg["aws_region"]
    bucket = retrain_cfg["s3_bucket"]
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    prefix = f"retraining/run-{run_stamp}"

    boto_sess = boto3.Session(region_name=region)
    s3 = boto_sess.client("s3")

    train_key = f"{prefix}/data/train/train.parquet"
    val_key = f"{prefix}/data/val/val.parquet"
    print(f"Uploading retraining Parquet splits to s3://{bucket}/{prefix}/data/ ...")
    s3.upload_file(str(train_path), bucket, train_key)
    s3.upload_file(str(val_path), bucket, val_key)

    sm_session = sagemaker.Session(boto_session=boto_sess, default_bucket=bucket)
    estimator = XGBoost(
        entry_point="train.py",
        source_dir="src/retraining/sagemaker_src",
        framework_version="1.7-1",
        py_version="py3",
        role=role_arn,
        instance_count=1,
        instance_type=retrain_cfg["sagemaker_instance_type"],
        output_path=f"s3://{bucket}/{prefix}/output",
        code_location=f"s3://{bucket}/{prefix}/code",
        sagemaker_session=sm_session,
        hyperparameters=hyperparams,
        max_run=1200,
    )

    job_name = f"shadow-ml-ctr-{run_stamp}"
    print(f"Launching ephemeral SageMaker job '{job_name}' on {retrain_cfg['sagemaker_instance_type']}...")
    estimator.fit(
        inputs={
            "train": f"s3://{bucket}/{prefix}/data/train",
            "validation": f"s3://{bucket}/{prefix}/data/val",
        },
        job_name=job_name,
        wait=True,
        logs="All",
    )

    model_s3_uri = estimator.model_data
    parsed = urlparse(model_s3_uri)
    tar_path = extract_dir / "model.tar.gz"
    print(f"Downloading SageMaker model artifacts from {model_s3_uri} ...")
    s3.download_file(parsed.netloc, parsed.path.lstrip("/"), str(tar_path))

    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_dir)

    return extract_dir, job_name

def main() -> None:
    parser = argparse.ArgumentParser(description="Drift-triggered retraining and MLflow promotion.")
    parser.add_argument("--backend", choices=["local", "sagemaker"], default="local")
    parser.add_argument("--force", action="store_true", help="Retrain even if latest drift_detected is false.")
    parser.add_argument("--force-promote", action="store_true", help="Promote candidate regardless of gate.")
    args = parser.parse_args()

    with open("configs/params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    mlflow_cfg = cfg["mlflow"]
    xgb_cfg = cfg["training"]["xgboost"]
    retrain_cfg = cfg["retraining"]

    latest_drift = fetch_latest_drift_report()
    if latest_drift is None and not args.force:
        print("No drift reports found in PostgreSQL. Run Phase 4 drift check first or pass --force.")
        return

    drift_detected = bool(latest_drift["drift_detected"]) if latest_drift else False
    drift_id = int(latest_drift["id"]) if latest_drift else -1
    if not drift_detected and not args.force:
        print(f"Latest drift_report #{drift_id} has drift_detected=False. Skipping retraining.")
        return

    print(
        f"Trigger accepted (drift_report_id={drift_id}, drift_detected={drift_detected}, "
        f"backend={args.backend})"
    )

    train_df, base_val_df, live_holdout_df = build_retraining_datasets(
        baseline_window_rows=int(retrain_cfg["baseline_window_rows"]),
        min_labeled_rows=int(retrain_cfg["min_labeled_rows"]),
        live_sample_weight=float(retrain_cfg["live_sample_weight"]),
    )
    print(
        f"Dataset ready | train={len(train_df):,} | "
        f"baseline_val={len(base_val_df):,} | live_holdout={len(live_holdout_df):,}"
    )

    hyperparams = {
        "hash-buckets": data_cfg["hash_buckets"],
        "n-estimators": xgb_cfg["n_estimators"],
        "max-depth": xgb_cfg["max_depth"],
        "learning-rate": xgb_cfg["learning_rate"],
        "subsample": xgb_cfg["subsample"],
        "colsample-bytree": xgb_cfg["colsample_bytree"],
        "random-state": cfg["training"]["random_state"],
    }

    job_name = f"local-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    with tempfile.TemporaryDirectory(prefix="shadow_retrain_") as tmp_str:
        tmp_dir = Path(tmp_str)
        train_dir = tmp_dir / "train"
        val_dir = tmp_dir / "val"
        model_dir = tmp_dir / "model"
        train_dir.mkdir()
        val_dir.mkdir()
        model_dir.mkdir()

        train_path = train_dir / "train.parquet"
        val_path = val_dir / "val.parquet"
        train_df.to_parquet(train_path, index=False)
        live_holdout_df.to_parquet(val_path, index=False)

        if args.backend == "sagemaker":
            artifact_dir, job_name = run_sagemaker_training(
                train_path=train_path,
                val_path=val_path,
                extract_dir=model_dir,
                retrain_cfg=retrain_cfg,
                hyperparams=hyperparams,
            )
        else:
            artifact_dir = run_local_training(
                train_dir=train_dir,
                val_dir=val_dir,
                model_dir=model_dir,
                hyperparams=hyperparams,
            )

        cand_model, cand_prep = reconstruct_artifacts(artifact_dir)

        # Load current @champion for apples-to-apples comparison
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", mlflow_cfg["tracking_uri"])
        model_name = mlflow_cfg["registered_model_name"]
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(mlflow_cfg["experiment_name"])
        client = MlflowClient(tracking_uri=tracking_uri)

        champ_mv = client.get_model_version_by_alias(model_name, "champion")
        champ_model = mlflow.xgboost.load_model(f"models:/{model_name}@champion")
        champ_model.set_params(n_jobs=1)
        champ_prep_path = mlflow.artifacts.download_artifacts(
            run_id=champ_mv.run_id,
            artifact_path="preprocessor/preprocessor.joblib",
        )
        champ_prep = CriteoPreprocessor.load(champ_prep_path)

        champ_live = evaluate_model(champ_model, champ_prep, live_holdout_df, benchmark_latency=True)
        champ_base = evaluate_model(champ_model, champ_prep, base_val_df)

        cand_live = evaluate_model(cand_model, cand_prep, live_holdout_df, benchmark_latency=True)
        cand_base = evaluate_model(cand_model, cand_prep, base_val_df)

        live_improved = (
            cand_live["log_loss"] <= champ_live["log_loss"] - float(retrain_cfg["min_logloss_improvement"])
        )
        baseline_safe = (
            cand_base["log_loss"] <= champ_base["log_loss"] + float(retrain_cfg["max_baseline_regression"])
        )
        latency_safe = cand_live["p95_ms"] <= float(retrain_cfg["max_p95_latency_ms"])
        promote = bool(args.force_promote or (live_improved and baseline_safe and latency_safe))

        prep_out = tmp_dir / "preprocessor.joblib"
        cand_prep.save(prep_out)

        with mlflow.start_run(run_name=f"retrain-{args.backend}-{job_name}"):
            mlflow.set_tags(
                {
                    "trigger_drift_report_id": str(drift_id),
                    "training_backend": args.backend,
                    "training_job_name": job_name,
                    "promoted": str(promote).lower(),
                }
            )
            mlflow.log_params(
                {
                    "model_family": "xgboost",
                    "live_sample_weight": retrain_cfg["live_sample_weight"],
                    "train_rows": len(train_df),
                    **xgb_cfg,
                }
            )
            mlflow.log_metrics(
                {
                    "live_holdout_roc_auc": cand_live["roc_auc"],
                    "live_holdout_log_loss": cand_live["log_loss"],
                    "baseline_val_roc_auc": cand_base["roc_auc"],
                    "baseline_val_log_loss": cand_base["log_loss"],
                    "champion_live_log_loss": champ_live["log_loss"],
                    "champion_baseline_log_loss": champ_base["log_loss"],
                    "single_row_p95_ms": cand_live["p95_ms"],
                }
            )
            mlflow.log_artifact(str(prep_out), artifact_path="preprocessor")
            model_info = mlflow.xgboost.log_model(cand_model, artifact_path="model")
            new_mv = mlflow.register_model(model_info.model_uri, model_name)

        reload_result: dict[str, Any] = {"status": "skipped"}
        if promote:
            client.set_registered_model_alias(model_name, "previous-champion", champ_mv.version)
            client.set_registered_model_alias(model_name, "champion", new_mv.version)
            try:
                resp = httpx.post(f"{retrain_cfg['fastapi_url']}/reload-models", timeout=30.0)
                resp.raise_for_status()
                reload_result = resp.json()
            except Exception as exc:
                reload_result = {"status": f"reload_failed:{type(exc).__name__}", "detail": str(exc)}

        verdict = {
            "backend": args.backend,
            "job_name": job_name,
            "registered_version": str(new_mv.version),
            "previous_champion_version": str(champ_mv.version),
            "promoted": promote,
            "gates": {
                "live_improved": live_improved,
                "baseline_safe": baseline_safe,
                "latency_safe": latency_safe,
            },
            "champion_metrics": {
                "live_log_loss": round(champ_live["log_loss"], 5),
                "live_roc_auc": round(champ_live["roc_auc"], 5),
                "baseline_log_loss": round(champ_base["log_loss"], 5),
                "p95_ms": round(champ_live["p95_ms"], 2),
            },
            "candidate_metrics": {
                "live_log_loss": round(cand_live["log_loss"], 5),
                "live_roc_auc": round(cand_live["roc_auc"], 5),
                "baseline_log_loss": round(cand_base["log_loss"], 5),
                "p95_ms": round(cand_live["p95_ms"], 2),
            },
            "fastapi_reload": reload_result,
        }
        print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()