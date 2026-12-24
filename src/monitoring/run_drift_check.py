from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from scipy.stats import ks_2samp
from sklearn.metrics import log_loss, roc_auc_score

from src.serving.db import fetch_recent_predictions, insert_drift_report
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    ref_clean = ref[~np.isnan(ref)]
    cur_clean = cur[~np.isnan(cur)]
    if len(ref_clean) == 0 or len(cur_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_clean, quantiles))

    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_clean, bins=edges)
    cur_counts, _ = np.histogram(cur_clean, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_clean), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur_clean), 1), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in NUM_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    for col in CAT_FEATURES:
        out[col] = df[col].fillna("MISSING").astype(str)
    return out


def compute_online_metrics(logs_df: pd.DataFrame) -> dict[str, Any]:
    labeled = logs_df.dropna(subset=["actual_label"]).copy()
    if len(labeled) < 20 or labeled["actual_label"].nunique() < 2:
        return {"labeled_rows": int(len(labeled)), "status": "insufficient_labels"}

    y_true = labeled["actual_label"].astype(int).to_numpy()
    champ_p = np.clip(labeled["champion_prob"].to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6)
    metrics: dict[str, Any] = {
        "labeled_rows": int(len(labeled)),
        "live_ctr": round(float(y_true.mean()), 4),
        "champion_auc": round(float(roc_auc_score(y_true, champ_p)), 4),
        "champion_logloss": round(float(log_loss(y_true, champ_p)), 4),
    }

    chall_labeled = labeled[labeled["challenger_status"] == "ok"].dropna(
        subset=["challenger_prob"]
    )
    if len(chall_labeled) >= 20 and chall_labeled["actual_label"].nunique() == 2:
        y_c = chall_labeled["actual_label"].astype(int).to_numpy()
        chall_p = np.clip(
            chall_labeled["challenger_prob"].to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6
        )
        metrics["challenger_auc"] = round(float(roc_auc_score(y_c, chall_p)), 4)
        metrics["challenger_logloss"] = round(float(log_loss(y_c, chall_p)), 4)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently AI and PSI drift checks.")
    parser.add_argument("--window-size", type=int, default=500)
    parser.add_argument("--ref-sample-size", type=int, default=10000)
    args = parser.parse_args()

    with open("configs/params.yaml", "r", encoding="utf-8") as f:
        drift_cfg = yaml.safe_load(f)["drift"]

    psi_threshold = float(drift_cfg["psi_threshold"])
    ks_alpha = float(drift_cfg["ks_p_value_threshold"])
    disagreement_delta = float(drift_cfg["disagreement_delta"])

    rows = fetch_recent_predictions(limit=args.window_size)
    if len(rows) < 50:
        raise RuntimeError(
            f"Only {len(rows)} rows found in prediction_logs. Replay traffic first."
        )

    logs_df = pd.DataFrame(rows)
    cur_features = prepare_feature_frame(pd.json_normalize(logs_df["features"]))

    ref_full = pd.read_parquet("data/processed/baseline_train.parquet")
    ref_sample = ref_full.sample(
        n=min(args.ref_sample_size, len(ref_full)),
        random_state=42,
    )
    ref_features = prepare_feature_frame(ref_sample)

    # 1. Numeric PSI and KS tests
    numeric_stats: dict[str, dict[str, Any]] = {}
    drifted_numeric_count = 0
    for col in NUM_FEATURES:
        ref_vals = ref_features[col].to_numpy(dtype=np.float64)
        cur_vals = cur_features[col].to_numpy(dtype=np.float64)
        psi_val = compute_psi(ref_vals, cur_vals)

        ref_non_null = ref_vals[~np.isnan(ref_vals)]
        cur_non_null = cur_vals[~np.isnan(cur_vals)]
        ks_p = (
            float(ks_2samp(ref_non_null, cur_non_null).pvalue)
            if len(ref_non_null) > 0 and len(cur_non_null) > 0
            else 1.0
        )
        is_drifted = psi_val >= psi_threshold or (ks_p < ks_alpha and psi_val >= 0.10)
        if is_drifted:
            drifted_numeric_count += 1
        numeric_stats[col] = {
            "psi": round(psi_val, 4),
            "ks_p_value": round(ks_p, 6),
            "drifted": is_drifted,
        }

    max_psi = max(v["psi"] for v in numeric_stats.values())

    # 2. Evidently AI full-feature drift report
    evidently_report = Report(metrics=[DataDriftPreset()])
    evidently_report.run(reference_data=ref_features, current_data=cur_features)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    html_path = reports_dir / f"drift_report_{ts}.html"
    evidently_report.save_html(str(html_path))

    ev_dict = evidently_report.as_dict()
    dataset_drift_summary = ev_dict["metrics"][0]["result"]
    evidently_drifted_cols = int(dataset_drift_summary.get("number_of_drifted_columns", 0))
    evidently_dataset_drift = bool(dataset_drift_summary.get("dataset_drift", False))

    # 3. Shadow disagreement, latency, and live accuracy
    ok_shadow = logs_df[logs_df["challenger_status"] == "ok"].dropna(
        subset=["challenger_prob", "challenger_latency_ms"]
    )
    if len(ok_shadow) > 0:
        abs_diff = (ok_shadow["champion_prob"] - ok_shadow["challenger_prob"]).abs()
        disagreement_rate = float((abs_diff >= disagreement_delta).mean())
        mean_abs_diff = float(abs_diff.mean())
        chall_p95_ms = float(np.percentile(ok_shadow["challenger_latency_ms"], 95))
    else:
        disagreement_rate = 0.0
        mean_abs_diff = 0.0
        chall_p95_ms = 0.0

    champ_p95_ms = float(np.percentile(logs_df["champion_latency_ms"], 95))
    chall_error_rate = float((logs_df["challenger_status"] != "ok").mean())
    online_metrics = compute_online_metrics(logs_df)

    drift_detected = bool(
        max_psi >= psi_threshold
        or drifted_numeric_count >= 3
        or evidently_dataset_drift
    )

    payload = {
        "html_report_path": str(html_path),
        "evidently_dataset_drift": evidently_dataset_drift,
        "evidently_drifted_columns": evidently_drifted_cols,
        "drifted_numeric_count": drifted_numeric_count,
        "max_psi": round(max_psi, 4),
        "disagreement_rate": round(disagreement_rate, 4),
        "mean_abs_prob_diff": round(mean_abs_diff, 4),
        "champion_p95_ms": round(champ_p95_ms, 2),
        "challenger_p95_ms": round(chall_p95_ms, 2),
        "challenger_error_rate": round(chall_error_rate, 4),
        "online_metrics": online_metrics,
        "numeric_psi": numeric_stats,
    }

    report_id = insert_drift_report(
        window_size=len(logs_df),
        max_psi=max_psi,
        drifted_features=evidently_drifted_cols,
        disagreement_rate=disagreement_rate,
        drift_detected=drift_detected,
        report_payload=payload,
    )

    summary = {
        "drift_report_id": report_id,
        "window_size": len(logs_df),
        "drift_detected": drift_detected,
        "max_psi": round(max_psi, 4),
        "evidently_drifted_columns": evidently_drifted_cols,
        "disagreement_rate": round(disagreement_rate, 4),
        "champion_p95_ms": round(champ_p95_ms, 2),
        "challenger_p95_ms": round(chall_p95_ms, 2),
        "online_metrics": online_metrics,
        "html_report": str(html_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()