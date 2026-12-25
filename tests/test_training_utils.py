import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.model import CriteoEmbeddingNet
from src.training.train_challenger import (
    benchmark_p95_latency_ms as benchmark_challenger_p95_latency_ms,
)
from src.training.train_challenger import evaluate
from src.training.train_champion import (
    benchmark_p95_latency_ms as benchmark_champion_p95_latency_ms,
)


class DummyXGBModel:
    def __init__(self) -> None:
        self.calls = 0

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self.calls += 1
        assert x.shape[0] == 1
        return np.array([[0.3, 0.7]], dtype=np.float32)


def _small_net() -> CriteoEmbeddingNet:
    return CriteoEmbeddingNet(
        num_numeric=13,
        num_categorical=26,
        hash_buckets=32,
        embedding_dim=4,
        hidden_dims=[16],
        dropout=0.1,
    )


def test_champion_benchmark_caps_at_dataset_length() -> None:
    model = DummyXGBModel()
    x_val = np.zeros((5, 39), dtype=np.float32)

    p95 = benchmark_champion_p95_latency_ms(model, x_val, n_runs=200)

    assert model.calls == 5
    assert isinstance(p95, float)
    assert p95 >= 0.0


def test_challenger_benchmark_sets_eval_mode_and_caps_runs() -> None:
    model = _small_net().train()
    x_num = np.zeros((4, 13), dtype=np.float32)
    x_cat = np.zeros((4, 26), dtype=np.int64)

    p95 = benchmark_challenger_p95_latency_ms(model, x_num, x_cat, n_runs=50)

    assert not model.training
    assert isinstance(p95, float)
    assert p95 >= 0.0


def test_evaluate_returns_valid_auc_and_logloss() -> None:
    torch.manual_seed(42)
    model = _small_net().train()
    x_num = torch.randn(16, 13)
    x_cat = torch.randint(0, 32, (16, 26), dtype=torch.long)
    y = torch.tensor([0.0, 1.0] * 8, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_num, x_cat, y), batch_size=8)

    auc, logloss = evaluate(model, loader, torch.device("cpu"))

    assert not model.training
    assert 0.0 <= auc <= 1.0
    assert logloss >= 0.0
