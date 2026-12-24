from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp
from sqlalchemy import create_engine, text

from src.monitoring.run_drift_check import compute_psi
from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "configs" / "params.yaml"
DVC_YAML_PATH = PROJECT_ROOT / "dvc.yaml"
DVC_LOCK_PATH = PROJECT_ROOT / "dvc.lock"
SCHEMA_PATH = PROJECT_ROOT / "data" / "processed" / "schema_summary.json"
MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "criteo_chronological.parquet"

SPLIT_FILES = {
    "baseline_train": DATA_DIR / "baseline_train.parquet",
    "baseline_val": DATA_DIR / "baseline_val.parquet",
    "live_stream": DATA_DIR / "live_stream.parquet",
}


def _safe_float(val: Any, digits: int | None = None) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits) if digits is not None else f


def _ms_to_iso(ms: Any) -> str | None:
    if ms is None:
        return None
    try:
        return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _file_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path.relative_to(PROJECT_ROOT)), "size_mb": 0.0}
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
    }


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_params() -> dict[str, Any]:
    return load_yaml_file(PARAMS_PATH)


def load_schema_summary() -> dict[str, Any]:
    if not SCHEMA_PATH.exists():
        return {}
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class DataCache:
    """Thread-safe lazy cache for Parquet splits and derived analytics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._splits: dict[str, pd.DataFrame] = {}
        self._ctr_timeline: dict[str, Any] | None = None
        self._numeric_stats: dict[str, Any] | None = None
        self._cat_stats: dict[str, Any] | None = None

    def get_split(self, name: str) -> pd.DataFrame:
        if name not in SPLIT_FILES:
            raise KeyError(f"Unknown split: {name}")
        with self._lock:
            if name not in self._splits:
                path = SPLIT_FILES[name]
                if not path.exists():
                    raise FileNotFoundError(f"Parquet file missing: {path}")
                self._splits[name] = pd.read_parquet(path)
            return self._splits[name]

    def get_ctr_timeline(self, bins_per_split: int = 24) -> dict[str, Any]:
        with self._lock:
            if self._ctr_timeline is not None:
                return self._ctr_timeline

        points: list[dict[str, Any]] = []
        cursor = 0
        split_bounds: list[dict[str, Any]] = []
        for split_name in ("baseline_train", "baseline_val", "live_stream"):
            if not SPLIT_FILES[split_name].exists():
                continue
            df = self.get_split(split_name)
            n = len(df)
            labels = df[TARGET_COLUMN].to_numpy(dtype=np.float64)
            n_bins = max(4, round(bins_per_split * (n / 250_000)))
            edges = np.linspace(0, n, n_bins + 1, dtype=int)
            split_start = cursor
            for i in range(n_bins):
                lo, hi = int(edges[i]), int(edges[i + 1])
                chunk = labels[lo:hi]
                if len(chunk) == 0:
                    continue
                points.append(
                    {
                        "split": split_name,
                        "start_row": cursor + lo,
                        "end_row": cursor + hi,
                        "mid_row": cursor + (lo + hi) // 2,
                        "rows": int(len(chunk)),
                        "ctr": round(float(chunk.mean()), 5),
                        "positives": int(chunk.sum()),
                    }
                )
            cursor += n
            split_bounds.append(
                {
                    "split": split_name,
                    "start_row": split_start,
                    "end_row": cursor,
                    "rows": int(n),
                    "ctr": round(float(labels.mean()), 5),
                }
            )

        result = {"total_rows": cursor, "splits": split_bounds, "points": points}
        with self._lock:
            self._ctr_timeline = result
        return result

    def get_feature_overview(self) -> dict[str, Any]:
        with self._lock:
            if self._numeric_stats is not None and self._cat_stats is not None:
                return {"numeric": self._numeric_stats, "categorical": self._cat_stats}

        train_df = self.get_split("baseline_train")
        val_df = self.get_split("baseline_val")
        live_df = self.get_split("live_stream")
        schema = load_schema_summary()
        params = load_params()
        hash_buckets = int(params.get("data", {}).get("hash_buckets", 2048))

        # Sample evenly for responsive PSI / KS summary across all numeric columns
        rng = np.random.default_rng(42)
        ref_idx = rng.choice(len(train_df), size=min(20000, len(train_df)), replace=False)
        live_idx = rng.choice(len(live_df), size=min(20000, len(live_df)), replace=False)

        numeric_out: list[dict[str, Any]] = []
        for col in NUM_FEATURES:
            tr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
            va = pd.to_numeric(val_df[col], errors="coerce").to_numpy(dtype=np.float64)
            lv = pd.to_numeric(live_df[col], errors="coerce").to_numpy(dtype=np.float64)
            tr_valid = tr[~np.isnan(tr)]
            psi_live = compute_psi(tr[ref_idx], lv[live_idx])
            ks_p = float(ks_2samp(tr[ref_idx][~np.isnan(tr[ref_idx])], lv[live_idx][~np.isnan(lv[live_idx])]).pvalue)
            numeric_out.append(
                {
                    "name": col,
                    "null_rate": round(float(np.isnan(tr).mean()), 5),
                    "zero_rate": round(float((tr_valid == 0).mean()) if len(tr_valid) else 0.0, 4),
                    "mean": _safe_float(np.nanmean(tr), 4),
                    "std": _safe_float(np.nanstd(tr), 4),
                    "median": _safe_float(np.nanmedian(tr), 4),
                    "p95": _safe_float(np.nanpercentile(tr_valid, 95) if len(tr_valid) else 0.0, 4),
                    "p99": _safe_float(np.nanpercentile(tr_valid, 99) if len(tr_valid) else 0.0, 4),
                    "min": _safe_float(np.nanmin(tr_valid) if len(tr_valid) else 0.0, 4),
                    "max": _safe_float(np.nanmax(tr_valid) if len(tr_valid) else 0.0, 4),
                    "val_mean": _safe_float(np.nanmean(va), 4),
                    "live_mean": _safe_float(np.nanmean(lv), 4),
                    "natural_psi": _safe_float(psi_live, 4),
                    "natural_ks_p": _safe_float(ks_p, 6),
                }
            )

        unique_map = schema.get("train_unique_categories", {})
        cat_out: list[dict[str, Any]] = []
        sample_tr = train_df.iloc[ref_idx]
        sample_lv = live_df.iloc[live_idx]
        for col in CAT_FEATURES:
            tr_vals = sample_tr[col].fillna("MISSING").astype(str)
            lv_vals = sample_lv[col].fillna("MISSING").astype(str)
            tr_set = set(tr_vals.unique())
            unseen_rate = float((~lv_vals.isin(tr_set)).mean())
            n_uniq = int(unique_map.get(col, train_df[col].nunique()))
            collision_ratio = round(n_uniq / max(hash_buckets, 1), 2)
            missing_rate = round(float((tr_vals == "MISSING").mean()), 4)
            cat_out.append(
                {
                    "name": col,
                    "unique_train": n_uniq,
                    "hash_buckets": hash_buckets,
                    "collision_ratio": collision_ratio,
                    "missing_rate": missing_rate,
                    "live_unseen_rate_sample": round(unseen_rate, 4),
                    "tier": (
                        "ultra-high"
                        if n_uniq >= 20000
                        else "high"
                        if n_uniq >= 1000
                        else "medium"
                        if n_uniq >= 50
                        else "low"
                    ),
                }
            )

        with self._lock:
            self._numeric_stats = numeric_out
            self._cat_stats = cat_out
        return {"numeric": numeric_out, "categorical": cat_out}

    def get_feature_detail(self, col: str, bins: int = 24, top_k: int = 12) -> dict[str, Any]:
        train_df = self.get_split("baseline_train")
        val_df = self.get_split("baseline_val")
        live_df = self.get_split("live_stream")

        if col in NUM_FEATURES:
            rng = np.random.default_rng(42)
            tr = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
            va = pd.to_numeric(val_df[col], errors="coerce").to_numpy(dtype=np.float64)
            lv = pd.to_numeric(live_df[col], errors="coerce").to_numpy(dtype=np.float64)
            tr_c = tr[~np.isnan(tr)]
            va_c = va[~np.isnan(va)]
            lv_c = lv[~np.isnan(lv)]

            # Use clipped [min, p99] for legible histogram bins while reporting outliers
            hi = float(np.percentile(tr_c, 99)) if len(tr_c) else 1.0
            lo = float(np.min(tr_c)) if len(tr_c) else 0.0
            if hi <= lo:
                hi = lo + 1.0

            edges = np.linspace(lo, hi, bins + 1)
            tr_h, _ = np.histogram(np.clip(tr_c, lo, hi), bins=edges)
            va_h, _ = np.histogram(np.clip(va_c, lo, hi), bins=edges)
            lv_h, _ = np.histogram(np.clip(lv_c, lo, hi), bins=edges)

            # CTR per bin on train split
            tr_sample_idx = rng.choice(len(train_df), size=min(100000, len(train_df)), replace=False)
            tr_s = np.clip(tr[tr_sample_idx], lo, hi)
            y_s = train_df[TARGET_COLUMN].to_numpy(dtype=np.float64)[tr_sample_idx]
            bin_ids = np.clip(np.digitize(tr_s, edges) - 1, 0, bins - 1)
            bin_ctr = []
            for b in range(bins):
                mask = bin_ids == b
                bin_ctr.append(_safe_float(y_s[mask].mean(), 4) if mask.sum() >= 30 else None)

            tr_pct = tr_h / max(len(tr_c), 1)
            va_pct = va_h / max(len(va_c), 1)
            lv_pct = lv_h / max(len(lv_c), 1)

            return {
                "name": col,
                "type": "numeric",
                "range": {"lo": _safe_float(lo, 4), "hi": _safe_float(hi, 4), "clipped_at_p99": True},
                "bins": [
                    {
                        "label": f"{edges[i]:.2f}",
                        "lo": _safe_float(edges[i], 4),
                        "hi": _safe_float(edges[i + 1], 4),
                        "train_pct": _safe_float(tr_pct[i], 5),
                        "val_pct": _safe_float(va_pct[i], 5),
                        "live_pct": _safe_float(lv_pct[i], 5),
                        "train_ctr": bin_ctr[i],
                    }
                    for i in range(bins)
                ],
                "stats": {
                    "baseline_train": {
                        "mean": _safe_float(tr_c.mean(), 4),
                        "std": _safe_float(tr_c.std(), 4),
                        "median": _safe_float(np.median(tr_c), 4),
                        "p95": _safe_float(np.percentile(tr_c, 95), 4),
                        "zero_rate": _safe_float((tr_c == 0).mean(), 4),
                    },
                    "baseline_val": {
                        "mean": _safe_float(va_c.mean(), 4),
                        "std": _safe_float(va_c.std(), 4),
                        "median": _safe_float(np.median(va_c), 4),
                        "p95": _safe_float(np.percentile(va_c, 95), 4),
                        "zero_rate": _safe_float((va_c == 0).mean(), 4),
                    },
                    "live_stream": {
                        "mean": _safe_float(lv_c.mean(), 4),
                        "std": _safe_float(lv_c.std(), 4),
                        "median": _safe_float(np.median(lv_c), 4),
                        "p95": _safe_float(np.percentile(lv_c, 95), 4),
                        "zero_rate": _safe_float((lv_c == 0).mean(), 4),
                    },
                },
            }

        if col in CAT_FEATURES:
            tr_vc = train_df[col].fillna("MISSING").astype(str).value_counts()
            lv_vc = live_df[col].fillna("MISSING").astype(str).value_counts()
            top_keys = tr_vc.head(top_k).index.tolist()
            n_tr = max(len(train_df), 1)
            n_lv = max(len(live_df), 1)

            # CTR for top categories
            sub = train_df[train_df[col].isin(top_keys)]
            ctr_map = sub.groupby(col)[TARGET_COLUMN].mean().to_dict()

            items = []
            for k in top_keys:
                items.append(
                    {
                        "value": str(k),
                        "train_count": int(tr_vc.get(k, 0)),
                        "train_pct": _safe_float(tr_vc.get(k, 0) / n_tr, 5),
                        "live_pct": _safe_float(lv_vc.get(k, 0) / n_lv, 5),
                        "ctr": _safe_float(ctr_map.get(k), 4),
                    }
                )
            return {
                "name": col,
                "type": "categorical",
                "unique_train": int(len(tr_vc)),
                "unique_live": int(len(lv_vc)),
                "top_k": items,
                "coverage_pct": _safe_float(tr_vc.head(top_k).sum() / n_tr, 4),
            }

        raise KeyError(f"Unknown feature: {col}")

    def sample_rows(
        self,
        split: str = "live_stream",
        offset: int = 0,
        limit: int = 20,
        label_filter: int | None = None,
    ) -> dict[str, Any]:
        df = self.get_split(split)
        if label_filter in (0, 1):
            df = df[df[TARGET_COLUMN] == label_filter]
        total = len(df)
        slice_df = df.iloc[offset : offset + limit]
        rows = []
        for idx, row in slice_df.iterrows():
            rec: dict[str, Any] = {"row_index": int(idx), "label": int(row[TARGET_COLUMN])}
            for c in NUM_FEATURES:
                rec[c] = _safe_float(row[c], 4)
            for c in CAT_FEATURES:
                v = row[c]
                rec[c] = "MISSING" if pd.isna(v) else str(v)
            rows.append(rec)
        return {"split": split, "total": int(total), "offset": int(offset), "limit": int(limit), "rows": rows}


cache = DataCache()


def get_mlflow_snapshot() -> dict[str, Any]:
    if not MLFLOW_DB_PATH.exists():
        return {"available": False, "experiments": [], "runs": [], "model_versions": [], "aliases": {}}

    conn = sqlite3.connect(f"file:{MLFLOW_DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        experiments = [
            dict(r) for r in cur.execute("SELECT experiment_id, name, lifecycle_stage FROM experiments").fetchall()
        ]
        raw_runs = cur.execute(
            """
            SELECT run_uuid, name, status, start_time, end_time, experiment_id, lifecycle_stage
            FROM runs
            ORDER BY start_time DESC
            """
        ).fetchall()

        runs = []
        for r in raw_runs:
            run_id = r["run_uuid"]
            duration_s = None
            if r["start_time"] is not None and r["end_time"] is not None:
                duration_s = round(max(0, (r["end_time"] - r["start_time"]) / 1000.0), 2)

            metric_rows = cur.execute(
                "SELECT key, value, step FROM metrics WHERE run_uuid = ? ORDER BY key, step",
                (run_id,),
            ).fetchall()
            latest_metrics: dict[str, float | None] = {}
            metric_history: dict[str, list[dict[str, Any]]] = {}
            for m in metric_rows:
                val = _safe_float(m["value"], 6)
                latest_metrics[m["key"]] = val
                metric_history.setdefault(m["key"], []).append({"step": int(m["step"]), "value": val})

            params = {
                p["key"]: p["value"]
                for p in cur.execute("SELECT key, value FROM params WHERE run_uuid = ?", (run_id,)).fetchall()
            }
            tags = {
                t["key"]: t["value"]
                for t in cur.execute(
                    "SELECT key, value FROM tags WHERE run_uuid = ? AND key NOT LIKE 'mlflow.%'",
                    (run_id,),
                ).fetchall()
            }
            runs.append(
                {
                    "run_id": run_id,
                    "short_id": run_id[:8],
                    "name": r["name"],
                    "status": r["status"],
                    "experiment_id": r["experiment_id"],
                    "started_at": _ms_to_iso(r["start_time"]),
                    "ended_at": _ms_to_iso(r["end_time"]),
                    "duration_s": duration_s,
                    "metrics": latest_metrics,
                    "metric_history": metric_history,
                    "params": params,
                    "tags": tags,
                }
            )

        raw_mvs = cur.execute(
            """
            SELECT name, version, run_id, status, creation_time, last_updated_time, description
            FROM model_versions
            ORDER BY version ASC
            """
        ).fetchall()
        raw_aliases = cur.execute("SELECT name, alias, version FROM registered_model_aliases").fetchall()
        aliases_by_version: dict[int, list[str]] = {}
        alias_map: dict[str, dict[str, Any]] = {}
        run_lookup = {r["run_id"]: r for r in runs}

        for a in raw_aliases:
            v = int(a["version"])
            aliases_by_version.setdefault(v, []).append(a["alias"])

        model_versions = []
        for mv in raw_mvs:
            v = int(mv["version"])
            run_data = run_lookup.get(mv["run_id"], {})
            entry = {
                "name": mv["name"],
                "version": v,
                "run_id": mv["run_id"],
                "short_run_id": mv["run_id"][:8] if mv["run_id"] else "",
                "run_name": run_data.get("name"),
                "status": mv["status"],
                "created_at": _ms_to_iso(mv["creation_time"]),
                "aliases": aliases_by_version.get(v, []),
                "model_family": run_data.get("params", {}).get("model_family", "unknown"),
                "metrics": run_data.get("metrics", {}),
                "params": run_data.get("params", {}),
                "tags": run_data.get("tags", {}),
                "duration_s": run_data.get("duration_s"),
            }
            model_versions.append(entry)
            for al in entry["aliases"]:
                alias_map[al] = entry

        # Extract promotion gate data from the latest retrain run
        retrain_runs = [r for r in runs if r["name"] and r["name"].startswith("retrain-") and r["status"] == "FINISHED"]
        latest_retrain = retrain_runs[0] if retrain_runs else None
        retrain_summary = None
        if latest_retrain:
            m = latest_retrain["metrics"]
            params = load_params()
            rc = params.get("retraining", {})
            champ_live_ll = m.get("champion_live_log_loss")
            cand_live_ll = m.get("live_holdout_log_loss")
            champ_base_ll = m.get("champion_baseline_log_loss")
            cand_base_ll = m.get("baseline_val_log_loss")
            p95 = m.get("single_row_p95_ms")
            min_imp = float(rc.get("min_logloss_improvement", 0.0005))
            max_reg = float(rc.get("max_baseline_regression", 0.015))
            max_p95 = float(rc.get("max_p95_latency_ms", 25.0))
            retrain_summary = {
                "run_id": latest_retrain["run_id"],
                "run_name": latest_retrain["name"],
                "started_at": latest_retrain["started_at"],
                "duration_s": latest_retrain["duration_s"],
                "backend": latest_retrain["tags"].get("training_backend", "local"),
                "job_name": latest_retrain["tags"].get("training_job_name", ""),
                "trigger_drift_report_id": latest_retrain["tags"].get("trigger_drift_report_id"),
                "promoted": latest_retrain["tags"].get("promoted") == "true",
                "train_rows": int(latest_retrain["params"].get("train_rows", 0) or 0),
                "live_sample_weight": float(latest_retrain["params"].get("live_sample_weight", rc.get("live_sample_weight", 25.0))),
                "metrics": {
                    "champion_live_log_loss": champ_live_ll,
                    "candidate_live_log_loss": cand_live_ll,
                    "live_improvement": _safe_float((champ_live_ll - cand_live_ll) if (champ_live_ll is not None and cand_live_ll is not None) else None, 6),
                    "candidate_live_roc_auc": m.get("live_holdout_roc_auc"),
                    "champion_baseline_log_loss": champ_base_ll,
                    "candidate_baseline_log_loss": cand_base_ll,
                    "baseline_delta": _safe_float((cand_base_ll - champ_base_ll) if (champ_base_ll is not None and cand_base_ll is not None) else None, 6),
                    "candidate_baseline_roc_auc": m.get("baseline_val_roc_auc"),
                    "candidate_p95_ms": p95,
                },
                "thresholds": {
                    "min_logloss_improvement": min_imp,
                    "max_baseline_regression": max_reg,
                    "max_p95_latency_ms": max_p95,
                },
                "gates": {
                    "live_improved": bool(cand_live_ll is not None and champ_live_ll is not None and cand_live_ll <= champ_live_ll - min_imp),
                    "baseline_safe": bool(cand_base_ll is not None and champ_base_ll is not None and cand_base_ll <= champ_base_ll + max_reg),
                    "latency_safe": bool(p95 is not None and p95 <= max_p95),
                },
            }

        return {
            "available": True,
            "experiments": experiments,
            "runs": runs,
            "model_versions": model_versions,
            "aliases": alias_map,
            "latest_retrain": retrain_summary,
            "stats": {
                "total_runs": len(runs),
                "finished_runs": sum(1 for r in runs if r["status"] == "FINISHED"),
                "failed_runs": sum(1 for r in runs if r["status"] == "FAILED"),
                "total_versions": len(model_versions),
            },
        }
    finally:
        conn.close()


def check_postgres_status(fetch_rows: bool = False) -> dict[str, Any]:
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://shadow:shadowpass@127.0.0.1:5432/shadow_ml",
    )
    try:
        eng = create_engine(db_url, connect_args={"connect_timeout": 1}, pool_pre_ping=True)
        with eng.connect() as conn:
            pred_count = int(conn.execute(text("SELECT COUNT(*) FROM prediction_logs")).scalar() or 0)
            labeled_count = int(
                conn.execute(text("SELECT COUNT(*) FROM prediction_logs WHERE actual_label IS NOT NULL")).scalar() or 0
            )
            drift_count = int(conn.execute(text("SELECT COUNT(*) FROM drift_reports")).scalar() or 0)
            out: dict[str, Any] = {
                "connected": True,
                "prediction_logs_count": pred_count,
                "labeled_count": labeled_count,
                "drift_reports_count": drift_count,
            }
            if fetch_rows:
                preds = conn.execute(
                    text(
                        """
                        SELECT request_id, created_at, champion_version, champion_prob,
                               champion_latency_ms, challenger_version, challenger_prob,
                               challenger_latency_ms, challenger_status, actual_label
                        FROM prediction_logs
                        ORDER BY created_at DESC
                        LIMIT 60
                        """
                    )
                ).mappings().all()
                drifts = conn.execute(
                    text(
                        """
                        SELECT id, created_at, window_size, max_psi, drifted_features,
                               disagreement_rate, drift_detected, report_payload
                        FROM drift_reports
                        ORDER BY id DESC
                        LIMIT 20
                        """
                    )
                ).mappings().all()
                out["recent_predictions"] = [
                    {**dict(r), "created_at": r["created_at"].isoformat() if r["created_at"] else None}
                    for r in preds
                ]
                out["drift_reports"] = [
                    {**dict(r), "created_at": r["created_at"].isoformat() if r["created_at"] else None}
                    for r in drifts
                ]
            return out
    except Exception as exc:
        return {
            "connected": False,
            "error": f"{type(exc).__name__}",
            "detail": str(exc).splitlines()[0][:180],
            "prediction_logs_count": 0,
            "labeled_count": 0,
            "drift_reports_count": 0,
            "recent_predictions": [],
            "drift_reports": [],
        }


def check_fastapi_health() -> dict[str, Any]:
    params = load_params()
    url = params.get("retraining", {}).get("fastapi_url", "http://127.0.0.1:8000")
    try:
        with httpx.Client(timeout=1.2) as client:
            resp = client.get(f"{url}/health")
            resp.raise_for_status()
            return {"online": True, "url": url, "health": resp.json()}
    except Exception as exc:
        return {"online": False, "url": url, "error": type(exc).__name__}


def list_evidently_reports() -> list[dict[str, Any]]:
    if not REPORTS_DIR.exists():
        return []
    files = sorted(REPORTS_DIR.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for f in files:
        stat = f.stat()
        out.append(
            {
                "filename": f.name,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "url": f"/api/reports/{f.name}",
            }
        )
    return out


def compute_drift_simulation(
    mode: str = "natural",
    intensity: float = 0.0,
    window_size: int = 1000,
    ref_sample_size: int = 10000,
) -> dict[str, Any]:
    """Compute real PSI & KS stats between baseline_train and live_stream (with optional synthetic drift)."""
    params = load_params()
    drift_cfg = params.get("drift", {})
    psi_threshold = float(drift_cfg.get("psi_threshold", 0.20))
    ks_alpha = float(drift_cfg.get("ks_p_value_threshold", 0.01))

    train_df = cache.get_split("baseline_train")
    live_df = cache.get_split("live_stream")

    ref_sample = train_df.sample(n=min(ref_sample_size, len(train_df)), random_state=42)
    cur_sample = live_df.iloc[: min(window_size, len(live_df))].copy()

    effective_intensity = max(0.0, min(1.0, float(intensity)))
    if mode == "drift" and effective_intensity <= 0.0:
        effective_intensity = 1.0

    if effective_intensity > 0.0:
        rng = np.random.default_rng(42)
        for col in ["I1", "I2", "I3", "I4", "I5"]:
            base = pd.to_numeric(cur_sample[col], errors="coerce").fillna(0.0)
            scale = 1.0 + 3.5 * effective_intensity
            shift = rng.uniform(25.0, 120.0, size=len(cur_sample)) * effective_intensity
            cur_sample[col] = (base * scale + shift).astype(np.float32)
        for col in ["C1", "C2", "C3", "C4", "C5"]:
            mask = rng.random(len(cur_sample)) < (0.65 * effective_intensity)
            cur_sample.loc[mask, col] = f"DRIFT_UNSEEN_{col}_9999"

    numeric_stats: list[dict[str, Any]] = []
    drifted_numeric = 0
    for col in NUM_FEATURES:
        r_vals = pd.to_numeric(ref_sample[col], errors="coerce").to_numpy(dtype=np.float64)
        c_vals = pd.to_numeric(cur_sample[col], errors="coerce").to_numpy(dtype=np.float64)
        psi_val = compute_psi(r_vals, c_vals)
        r_nn = r_vals[~np.isnan(r_vals)]
        c_nn = c_vals[~np.isnan(c_vals)]
        ks_res = ks_2samp(r_nn, c_nn) if len(r_nn) and len(c_nn) else None
        ks_stat = float(ks_res.statistic) if ks_res else 0.0
        ks_p = float(ks_res.pvalue) if ks_res else 1.0
        is_drifted = bool(psi_val >= psi_threshold or (ks_p < ks_alpha and psi_val >= 0.10))
        if is_drifted:
            drifted_numeric += 1
        numeric_stats.append(
            {
                "feature": col,
                "psi": _safe_float(psi_val, 4),
                "ks_stat": _safe_float(ks_stat, 4),
                "ks_p_value": _safe_float(ks_p, 6),
                "drifted": is_drifted,
                "ref_mean": _safe_float(np.nanmean(r_vals), 4),
                "cur_mean": _safe_float(np.nanmean(c_vals), 4),
            }
        )

    cat_stats: list[dict[str, Any]] = []
    drifted_cat = 0
    for col in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]:
        r_set = set(ref_sample[col].fillna("MISSING").astype(str).unique())
        c_ser = cur_sample[col].fillna("MISSING").astype(str)
        unseen = float((~c_ser.isin(r_set)).mean())
        is_cat_drift = unseen >= 0.25
        if is_cat_drift:
            drifted_cat += 1
        cat_stats.append(
            {
                "feature": col,
                "unseen_rate": _safe_float(unseen, 4),
                "drifted": is_cat_drift,
            }
        )

    max_psi = max((s["psi"] or 0.0) for s in numeric_stats) if numeric_stats else 0.0
    drift_detected = bool(max_psi >= psi_threshold or drifted_numeric >= 3 or drifted_cat >= 2)

    return {
        "mode": "drift" if effective_intensity > 0 else "natural",
        "intensity": round(effective_intensity, 2),
        "window_size": len(cur_sample),
        "ref_sample_size": len(ref_sample),
        "psi_threshold": psi_threshold,
        "ks_p_value_threshold": ks_alpha,
        "max_psi": _safe_float(max_psi, 4),
        "drifted_numeric_count": drifted_numeric,
        "drifted_cat_count": drifted_cat,
        "drift_detected": drift_detected,
        "numeric": sorted(numeric_stats, key=lambda x: x["psi"] or 0.0, reverse=True),
        "categorical": cat_stats,
    }


class LocalShadowEngine:
    """Lazy in-process inference engine loading MLflow @champion and @challenger for the Arena."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False
        self._load_error: str | None = None
        self.champion_model: Any = None
        self.champion_version: str | None = None
        self.champion_prep: Any = None
        self.challenger_model: Any = None
        self.challenger_version: str | None = None
        self.challenger_prep: Any = None
        self.history: deque[dict[str, Any]] = deque(maxlen=60)

    def _resolve_artifact_path(self, run_id: str, rel_subpath: str) -> Path:
        return PROJECT_ROOT / "mlruns" / "1" / run_id / "artifacts" / rel_subpath

    def ensure_loaded(self, force: bool = False) -> bool:
        with self._lock:
            if self._loaded and not force:
                return self._load_error is None
            try:
                import mlflow
                import mlflow.pytorch
                import mlflow.xgboost
                from mlflow.tracking import MlflowClient
                from src.training.preprocessor import CriteoPreprocessor

                params = load_params()
                mlflow_cfg = params["mlflow"]
                tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
                model_name = mlflow_cfg["registered_model_name"]

                mlflow.set_tracking_uri(tracking_uri)
                client = MlflowClient(tracking_uri=tracking_uri)

                champ_mv = client.get_model_version_by_alias(model_name, "champion")
                self.champion_model = mlflow.xgboost.load_model(f"models:/{model_name}@champion")
                if hasattr(self.champion_model, "set_params"):
                    self.champion_model.set_params(n_jobs=1)
                self.champion_version = str(champ_mv.version)

                champ_prep_local = ARTIFACTS_DIR / "preprocessor.joblib"
                try:
                    prep_path = mlflow.artifacts.download_artifacts(
                        run_id=champ_mv.run_id,
                        artifact_path="preprocessor/preprocessor.joblib",
                    )
                    self.champion_prep = CriteoPreprocessor.load(prep_path)
                except Exception:
                    self.champion_prep = CriteoPreprocessor.load(champ_prep_local)

                try:
                    chall_mv = client.get_model_version_by_alias(model_name, "challenger")
                    self.challenger_model = mlflow.pytorch.load_model(
                        f"models:/{model_name}@challenger",
                        map_location="cpu",
                    )
                    self.challenger_model.eval()
                    self.challenger_version = str(chall_mv.version)
                    try:
                        cp_path = mlflow.artifacts.download_artifacts(
                            run_id=chall_mv.run_id,
                            artifact_path="preprocessor/preprocessor.joblib",
                        )
                        self.challenger_prep = CriteoPreprocessor.load(cp_path)
                    except Exception:
                        self.challenger_prep = self.champion_prep
                except Exception:
                    self.challenger_model = None
                    self.challenger_version = None
                    self.challenger_prep = None

                self._loaded = True
                self._load_error = None
                return True
            except Exception as exc:
                self._loaded = True
                self._load_error = f"{type(exc).__name__}: {exc}"
                return False

    def predict(self, features: dict[str, Any], label: int | None = None, source: str = "manual") -> dict[str, Any]:
        if not self.ensure_loaded():
            raise RuntimeError(self._load_error or "Models failed to load")

        import torch

        cleaned: dict[str, Any] = {}
        for c in NUM_FEATURES:
            v = features.get(c)
            try:
                cleaned[c] = 0.0 if v is None or v == "" else float(v)
            except (TypeError, ValueError):
                cleaned[c] = 0.0
        for c in CAT_FEATURES:
            v = features.get(c)
            cleaned[c] = "MISSING" if v is None or str(v).strip() == "" else str(v)

        df = pd.DataFrame([cleaned])
        params = load_params()
        disagreement_delta = float(params.get("drift", {}).get("disagreement_delta", 0.15))

        t0 = time.perf_counter()
        x_xgb = self.champion_prep.transform_for_xgb(df)
        t_prep_champ = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        champ_prob = float(self.champion_model.predict_proba(x_xgb)[0, 1])
        t_inf_champ = (time.perf_counter() - t1) * 1000.0
        champ_total = t_prep_champ + t_inf_champ

        chall_prob = None
        chall_prep_ms = None
        chall_inf_ms = None
        chall_total = None
        chall_status = "unavailable"
        if self.challenger_model is not None:
            try:
                prep = self.challenger_prep or self.champion_prep
                c0 = time.perf_counter()
                x_num, x_cat = prep.transform_for_nn(df)
                chall_prep_ms = (time.perf_counter() - c0) * 1000.0
                c1 = time.perf_counter()
                with torch.no_grad():
                    logits = self.challenger_model(torch.from_numpy(x_num), torch.from_numpy(x_cat))
                    chall_prob = float(torch.sigmoid(logits).item())
                chall_inf_ms = (time.perf_counter() - c1) * 1000.0
                chall_total = chall_prep_ms + chall_inf_ms
                chall_status = "ok"
            except Exception as exc:
                chall_status = f"error:{type(exc).__name__}"

        abs_diff = abs(champ_prob - chall_prob) if chall_prob is not None else None
        disagreed = bool(abs_diff is not None and abs_diff >= disagreement_delta)

        record = {
            "request_id": str(uuid.uuid4())[:12],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "actual_label": label,
            "champion": {
                "version": self.champion_version,
                "prob": round(champ_prob, 6),
                "pred": int(champ_prob >= 0.5),
                "prep_ms": round(t_prep_champ, 3),
                "infer_ms": round(t_inf_champ, 3),
                "latency_ms": round(champ_total, 3),
            },
            "challenger": {
                "version": self.challenger_version,
                "status": chall_status,
                "prob": round(chall_prob, 6) if chall_prob is not None else None,
                "pred": int(chall_prob >= 0.5) if chall_prob is not None else None,
                "prep_ms": round(chall_prep_ms, 3) if chall_prep_ms is not None else None,
                "infer_ms": round(chall_inf_ms, 3) if chall_inf_ms is not None else None,
                "latency_ms": round(chall_total, 3) if chall_total is not None else None,
            },
            "abs_diff": round(abs_diff, 6) if abs_diff is not None else None,
            "disagreement_delta": disagreement_delta,
            "disagreed": disagreed,
            "features_preview": {k: cleaned[k] for k in ["I1", "I2", "I3", "I4", "I5", "C1", "C2", "C3"]},
        }
        with self._lock:
            self.history.appendleft(record)
        return record


shadow_engine = LocalShadowEngine()


def get_arena_preset_row(preset: str = "random") -> dict[str, Any]:
    live_df = cache.get_split("live_stream")
    if preset == "positive":
        sub = live_df[live_df[TARGET_COLUMN] == 1]
        row = sub.sample(n=1, random_state=int(time.time() * 1000) % 100000).iloc[0]
    elif preset == "negative":
        sub = live_df[live_df[TARGET_COLUMN] == 0]
        row = sub.sample(n=1, random_state=int(time.time() * 1000) % 100000).iloc[0]
    else:
        row = live_df.sample(n=1, random_state=int(time.time() * 1000) % 100000).iloc[0]

    features: dict[str, Any] = {}
    for c in NUM_FEATURES:
        features[c] = _safe_float(row[c], 4)
    for c in CAT_FEATURES:
        features[c] = "MISSING" if pd.isna(row[c]) else str(row[c])

    if preset == "drift":
        rng = np.random.default_rng()
        for c in ["I1", "I2", "I3", "I4", "I5"]:
            features[c] = round((features[c] or 0.0) * 4.5 + float(rng.uniform(25.0, 120.0)), 4)
        for c in ["C1", "C2", "C3", "C4", "C5"]:
            features[c] = f"DRIFT_UNSEEN_{c}_9999"

    return {"preset": preset, "label": int(row[TARGET_COLUMN]), "features": features}


class ActionRunner:
    """Runs whitelisted repository commands and buffers output for the UI Console."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def allowed_actions(self) -> dict[str, dict[str, Any]]:
        py = sys.executable
        return {
            "run_tests": {
                "title": "Run Test Suite",
                "description": "Execute pytest across all unit & serving tests",
                "cmd": [py, "-m", "pytest", "-v"],
                "category": "quality",
            },
            "drift_check": {
                "title": "Run Drift Check",
                "description": "Compute PSI, KS-test, and Evidently HTML report (requires PostgreSQL logs)",
                "cmd": [py, "-m", "src.monitoring.run_drift_check", "--window-size", "500"],
                "category": "monitoring",
            },
            "replay_normal": {
                "title": "Replay Normal Traffic",
                "description": "Send 200 live_stream rows to FastAPI /predict + /feedback",
                "cmd": [py, "-m", "src.monitoring.replay_traffic", "--n-requests", "200", "--mode", "normal"],
                "category": "serving",
            },
            "replay_drift": {
                "title": "Replay Drifted Traffic",
                "description": "Inject synthetic covariate shift on 200 rows and send to FastAPI",
                "cmd": [py, "-m", "src.monitoring.replay_traffic", "--n-requests", "200", "--mode", "drift"],
                "category": "monitoring",
            },
            "retrain_local": {
                "title": "Trigger Local Retraining",
                "description": "Run drift-triggered XGBoost retraining & MLflow promotion gate",
                "cmd": [py, "-m", "src.retraining.orchestrate", "--backend", "local"],
                "category": "retraining",
            },
            "reload_models": {
                "title": "Reload FastAPI Models",
                "description": "Zero-downtime POST /reload-models to pick up latest @champion/@challenger",
                "cmd": None,
                "category": "serving",
            },
        }

    def start(self, action_id: str) -> dict[str, Any]:
        actions = self.allowed_actions()
        if action_id not in actions:
            raise KeyError(f"Unknown action: {action_id}")
        spec = actions[action_id]
        job_id = str(uuid.uuid4())[:8]
        job: dict[str, Any] = {
            "job_id": job_id,
            "action_id": action_id,
            "title": spec["title"],
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "ended_at": None,
            "returncode": None,
            "output": "",
        }
        with self._lock:
            self._jobs[job_id] = job

        def _worker() -> None:
            try:
                if action_id == "reload_models":
                    url = load_params().get("retraining", {}).get("fastapi_url", "http://127.0.0.1:8000")
                    with httpx.Client(timeout=15.0) as client:
                        resp = client.post(f"{url}/reload-models")
                        job["output"] = f"HTTP {resp.status_code}\n{resp.text}"
                        job["returncode"] = 0 if resp.is_success else 1
                else:
                    proc = subprocess.Popen(
                        spec["cmd"],
                        cwd=str(PROJECT_ROOT),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    lines: list[str] = []
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        lines.append(line)
                        with self._lock:
                            job["output"] = "".join(lines[-250:])
                    proc.wait()
                    job["returncode"] = proc.returncode
                job["status"] = "succeeded" if job["returncode"] == 0 else "failed"
            except Exception as exc:
                job["output"] += f"\nERROR: {type(exc).__name__}: {exc}"
                job["status"] = "failed"
                job["returncode"] = -1
            finally:
                job["ended_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)[:15]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._jobs.get(job_id)


action_runner = ActionRunner()


def get_overview_payload() -> dict[str, Any]:
    params = load_params()
    schema = load_schema_summary()
    dvc_lock = load_yaml_file(DVC_LOCK_PATH)
    mlflow_snap = get_mlflow_snapshot()
    pg = check_postgres_status(fetch_rows=False)
    fastapi_status = check_fastapi_health()
    reports = list_evidently_reports()

    artifacts = {
        "preprocessor": _file_info(ARTIFACTS_DIR / "preprocessor.joblib"),
        "mlflow_db": _file_info(MLFLOW_DB_PATH),
        "raw_parquet": _file_info(RAW_DATA_PATH),
        "baseline_train": _file_info(SPLIT_FILES["baseline_train"]),
        "baseline_val": _file_info(SPLIT_FILES["baseline_val"]),
        "live_stream": _file_info(SPLIT_FILES["live_stream"]),
    }

    code_diagnostics = [
        {
            "severity": "warning",
            "title": "Numeric transform mismatch in SageMaker retraining script",
            "detail": (
                "src/training/preprocessor.py clips numeric features with np.maximum(x, 0.0), "
                "whereas src/retraining/sagemaker_src/train.py applies np.log1p(np.maximum(x, 0.0)). "
                "Keep aligned before scaling SageMaker promotions."
            ),
            "files": ["src/training/preprocessor.py", "src/retraining/sagemaker_src/train.py"],
        },
        {
            "severity": "info",
            "title": "Local inference engine ready",
            "detail": (
                "Shadow Arena runs directly on MLflow registered models (@champion & @challenger) "
                "in-process even when Docker PostgreSQL / FastAPI serving are offline."
            ),
            "files": ["src/ui/data_service.py", "src/serving/app.py"],
        },
        {
            "severity": "info",
            "title": "High-cardinality hash bucket compression",
            "detail": (
                "Features C3, C4, C12, C16, and C21 each exceed 53,000 unique values in baseline_train "
                f"and hash into {params.get('data', {}).get('hash_buckets', 2048)} embedding buckets (>25× collision ratio)."
            ),
            "files": ["configs/params.yaml", "src/training/model.py"],
        },
    ]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": "Shadow ML Platform",
            "dataset": schema.get("dataset", params.get("data", {}).get("dataset_name", "reczoo/Criteo_x1")),
            "total_rows": sum(v.get("rows", 0) for v in schema.get("splits", {}).values()),
            "num_features": len(NUM_FEATURES),
            "cat_features": len(CAT_FEATURES),
        },
        "splits": schema.get("splits", {}),
        "services": {
            "mlflow": {"connected": mlflow_snap["available"], "uri": params.get("mlflow", {}).get("tracking_uri")},
            "postgres": pg,
            "fastapi": fastapi_status,
            "arena_engine": {
                "loaded": shadow_engine._loaded,
                "champion_version": shadow_engine.champion_version,
                "challenger_version": shadow_engine.challenger_version,
            },
        },
        "mlflow": {
            "stats": mlflow_snap.get("stats", {}),
            "aliases": mlflow_snap.get("aliases", {}),
            "latest_retrain": mlflow_snap.get("latest_retrain"),
        },
        "reports_count": len(reports),
        "latest_report": reports[0] if reports else None,
        "artifacts": artifacts,
        "params": params,
        "dvc_lock": dvc_lock,
        "diagnostics": code_diagnostics,
    }


def get_system_config_payload() -> dict[str, Any]:
    params = load_params()
    dvc_yaml = load_yaml_file(DVC_YAML_PATH)
    dvc_lock = load_yaml_file(DVC_LOCK_PATH)

    src_modules = []
    for sub in ("data", "training", "serving", "monitoring", "retraining", "ui"):
        folder = PROJECT_ROOT / "src" / sub
        if not folder.exists():
            continue
        files = []
        for py_file in sorted(folder.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = str(py_file.relative_to(PROJECT_ROOT)).replace("\\", "/")
            try:
                loc = sum(1 for _ in py_file.open("r", encoding="utf-8", errors="ignore"))
            except OSError:
                loc = 0
            files.append({"path": rel, "lines": loc, "size_kb": round(py_file.stat().st_size / 1024, 1)})
        src_modules.append({"module": sub, "files": files, "total_lines": sum(f["lines"] for f in files)})

    test_files = []
    tests_dir = PROJECT_ROOT / "tests"
    if tests_dir.exists():
        for tf in sorted(tests_dir.glob("test_*.py")):
            loc = sum(1 for _ in tf.open("r", encoding="utf-8", errors="ignore"))
            test_files.append({"name": tf.name, "lines": loc})

    return {
        "params": params,
        "dvc_yaml": dvc_yaml,
        "dvc_lock": dvc_lock,
        "modules": src_modules,
        "tests": test_files,
        "actions": action_runner.allowed_actions(),
        "jobs": action_runner.list_jobs(),
    }
