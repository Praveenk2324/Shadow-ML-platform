from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.pytorch
import mlflow.xgboost
import torch
import yaml
from mlflow.tracking import MlflowClient

from src.training.preprocessor import CriteoPreprocessor

@dataclass
class LoadedBundle:
    preprocessor: CriteoPreprocessor
    champion_model: Any
    champion_version: str
    challenger_model: torch.nn.Module | None
    challenger_version: str | None

class ModelRegistryManager:
    def __init__(self, config_path: str = "configs/params.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            mlflow_cfg = yaml.safe_load(f)["mlflow"]

        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI", mlflow_cfg["tracking_uri"])
        self.model_name = mlflow_cfg["registered_model_name"]
        self._lock = threading.RLock()
        self._bundle: LoadedBundle | None = None

    @property
    def bundle(self) -> LoadedBundle:
        with self._lock:
            if self._bundle is None:
                raise RuntimeError("Models have not been loaded yet.")
            return self._bundle

    
