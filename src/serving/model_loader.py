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

    
    def load_models(self) -> LoadedBundle:
        mlflow.set_tracking_uri(self.tracking_uri)
        client = MlflowClient(tracking_uri=self.tracking_uri)

        champ_mv = client.get_model_version_by_alias(self.model_name, "champion")
        champion_model = mlflow.xgboost.load_model(f"models:/{self.model_name}@champion")

        prep_path = mlflow.artifacts.download_artifacts(
            run_id=champ_mv.run_id,
            artifact_path="preprocessor/preprocessor.joblib",
        )
        preprocessor = CriteoPreprocessor.load(prep_path)

        challenger_model = None
        challenger_version = None

        try: 
            chall_mv = client.get_model_version_by_alias(self.model_name, "challenger")
            challenger_model = mlflow.pytorch.load_model(
                f"models:/{self.model_name}@challenger",
                map_location="cpu"
            )
            challenger_model.eval()
            challenger_version = str(chall_mv.version)
        except Exception:
            challenger_model = None
            challenger_version = None
        
        new_bundle = LoadedBundle(
            preprocessor=preprocessor,
            champion_model=champion_model,
            champion_version=str(champ_mv.version),
            challenger_model=challenger_model,
            challenger_version=challenger_version,
        )
        with self._lock:
            self._bundle = new_bundle
        return new_bundle