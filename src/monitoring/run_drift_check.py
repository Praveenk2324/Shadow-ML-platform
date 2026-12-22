from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from evidently.presets import DataDriftPreset 
from evidently import Report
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
