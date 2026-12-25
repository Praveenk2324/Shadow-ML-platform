from __future__ import annotations

import argparse
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

from src.training.preprocessor import CAT_FEATURES, NUM_FEATURES, TARGET_COLUMN


def row_to_payload(row: pd.Series) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for col in NUM_FEATURES:
        val = row[col]
        payload[col] = None if pd.isna(val) else float(val)
    for col in CAT_FEATURES:
        val = row[col]
        payload[col] = "MISSING" if pd.isna(val) else str(val)
    return payload

def apply_synthetic_drift(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Inject realistic covariate shift and unseen campaign hashes to test alerting."""
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    for col in ["I1", "I2", "I3", "I4", "I5"]:
        base = pd.to_numeric(drifted[col], errors="coerce").fillna(0.0)
        drifted[col] = (base * 4.5 + rng.uniform(25.0, 120.0, size=len(drifted))).astype(
            np.float32
        )
    for col in ["C1", "C2", "C3", "C4", "C5"]:
        mask = rng.random(len(drifted)) < 0.65
        drifted.loc[mask, col] = f"DRIFT_UNSEEN_{col}_9999"

    return drifted

def main() -> None:
    parser = argparse.ArgumentParser(description="Replay Criteo live traffic to FastAPI.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--mode", choices=["normal", "drift"], default="normal")
    parser.add_argument("--send-feedback", action="store_true", default=True)
    parser.add_argument("--no-feedback", dest="send_feedback", action="store_false")
    args = parser.parse_args()

    live_df = pd.read_parquet("data/processed/live_stream.parquet")
    batch_df = live_df.iloc[args.start_idx : args.start_idx + args.n_requests].reset_index(
        drop=True
    )

    if args.mode == "drift":
        batch_df = apply_synthetic_drift(batch_df)


    feedback_records: list[dict[str, Any]] = []
    latencies: list[float] = []
    start_time = time.perf_counter()

    with httpx.Client(base_url=args.api_url, timeout=10.0) as client:
        for idx, row in batch_df.iterrows():
            payload = row_to_payload(row)
            resp = client.post("/predict", json=payload)
            resp.raise_for_status()
            body = resp.json()

            latencies.append(float(body["latency_ms"]))
            feedback_records.append(
                {
                    "request_id": body["request_id"],
                    "actual_label": int(row[TARGET_COLUMN])
                }
            )
            if (idx + 1) % 100 == 0:
                print(f"[{args.mode}] Sent {idx + 1}/{len(batch_df)} requests...")

        if args.send_feedback and feedback_records:
            time.sleep(1.5)
            fb_resp = client.post("/feedback", json={"records": feedback_records})
            fb_resp.raise_for_status()
            print(f"Delayed ground-truth backfilled: {fb_resp.json()['updated_rows']} rows")

    elapsed = time.perf_counter() - start_time
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    print(
        f"Replay complete ({args.mode}) | {len(batch_df)} requests in {elapsed:.1f}s | "
        f"Champion p50: {p50:.2f} ms | p95: {p95:.2f} ms"
    )

if __name__ == "__main__":
    main()