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
    latencies = []
    with torch.no_grad():
        for i in range(min(n_runs, len(x_num))):
            num_t = torch.from_numpy(x_num[i : i + 1])
            cat_t = torch.from_numpy(x_cat[i : i + 1])
            start = time.perf_counter()
            torch.sigmoid(model(num_t, cat_t))
            latencies.append((time.perf_counter() - start) * 1000.0)

    return float(np.percentile(latencies, 95))

def evaluate(
        model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for x_num, x_cat, y in loader:
            x_num = x_num.to(device)
            x_cat = x_cat.to(device)
            probs = torch.sigmoid(model(x_num, x_cat)).cpu().numpy()
            preds.append(probs)
            targets.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return float(roc_auc_score(y_true, y_pred)), float(log_loss(y_true, y_pred))

def main() -> None:
    with open("configs/params.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    mlflow_cfg = cfg["mlflow"]
    pt_cfg = cfg["training"]["pytorch"]
    seed = cfg["training"]["random_state"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training pytorch Challenger on {device}...")

    train_df = pd.read_parquet("data/processed/baseline_train.parquet")
    val_df = pd.read_parquet("data/processed/baseline_val.parquet")

    preprocessor_path = Path("artifacts/preprocessor.joblib")
    if preprocessor_path.exists():
        preprocessor = CriteoPreprocessor.load(preprocessor_path)
    else:
        preprocessor = CriteoPreprocessor(hash_buckets=data_cfg["hash_buckets"]).fit(train_df)
        preprocessor.save(preprocessor_path)

    x_num_train, x_cat_train = preprocessor.transform_for_nn(train_df)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    x_num_val, x_cat_val = preprocessor.transform_for_nn(val_df)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x_num_train),
            torch.from_numpy(x_cat_train),
            torch.from_numpy(y_train),
        ),
        batch_size=pt_cfg["batch_size"],
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
        torch.from_numpy(x_num_val),
            torch.from_numpy(x_cat_val),
            torch.from_numpy(y_val),
        ),
        batch_size=pt_cfg["batch_size"] * 2,
        shuffle=False,    
    )

    model = CriteoEmbeddingNet(
        num_numeric=len(NUM_FEATURES),
        num_categorical=len(CAT_FEATURES),
        hash_buckets=data_cfg["hash_buckets"],
        embedding_dim=pt_cfg["embedding_dim"],
        hidden_dims=pt_cfg["hidden_dims"],
        dropout=pt_cfg["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=pt_cfg["learning_rate"], weight_decay=1e-4)

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run(run_name="pytorch-challenger-baseline"):
        best_auc = 0.0
        best_logloss = float("inf")
        best_state = None

        for epoch in range(1, pt_cfg['epochs'] + 1):
            model.train()
            running_loss = 0.0
            for x_num, x_cat, y in train_loader:
                x_num = x_num.to(device)
                x_cat = x_cat.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                logits = model(x_num, x_cat)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * len(y)

            train_loss = running_loss / len(train_df)
            val_auc, val_logloss = evaluate(model, val_loader, device)
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_roc_auc": val_auc,
                    "val_log_loss": val_logloss,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch}/{pt_cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | Val LogLoss: {val_logloss:.4f}"
            )
            if val_auc > best_auc:
                best_auc = val_auc
                best_logloss = val_logloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()} 

        if best_state is not None:
            model.load_state_dict(best_state)
        model_cpu = model.to("cpu").eval()

        p95_ms = benchmark_p95_latency_ms(model_cpu, x_num_val, x_cat_val)

        mlflow.log_params(
            {
                "model_family": "pytorch_embedding_mlp",
                "hash_buckets": data_cfg["hash_buckets"],
                **pt_cfg,
            }
        )
        mlflow.log_metrics(
            {
                "best_val_roc_auc": best_auc,
                "best_val_log_loss": best_logloss,
                "single_row_p95_ms": p95_ms,
            }
        )
        mlflow.log_artifact(str(preprocessor_path), artifact_path="preprocessor")
        model_info = mlflow.pytorch.log_model(model_cpu, artifact_path="model")

        model_name = mlflow_cfg["registered_model_name"]
        mv = mlflow.register_model(model_info.model_uri, model_name)
        client = MlflowClient()
        client.set_registered_model_alias(model_name, "challenger", mv.version)

        print(
            f"Challenger registered (v{mv.version}) | "
            f"ROC-AUC: {best_auc:.4f} | LogLoss: {best_logloss:.4f} | p95: {p95_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()