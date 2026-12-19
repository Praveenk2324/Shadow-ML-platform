from __future__ import annotations

import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.training.model import CriteoEmbeddingNet
from src.training.preprocessor import (
    CAT_FEATURES,
    NUM_FEATURES,
    TARGET_COLUMN,
    CriteoPreprocessor,
)

def benchmark_p95_latency_ms(
        model: nn.Module, x_num: np.ndarray, x_cat: np.ndarray, n_runs: int = 200
) -> float:
    model.eval()
    preds = []
    latencies = []
    with torch.no_grad():
        for i in range(min(n_runs, len(x_num))):
            num_t = torch.from_numpy(x_num[i : i + 1])
            cat_t = torch.from_numpy(x_cat[i : i + 1])
            start = time.perf_counter()
            torch.sigmoid(model(num_t, cat_t))
            latencies.append((time.perf_counter() - start) * 1000.0)

    return float(np.percentile(latencies, 95))

