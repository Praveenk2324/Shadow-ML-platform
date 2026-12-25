from __future__ import annotations

import torch
from torch import nn


class CriteoEmbeddingNet(nn.Module):
    def __init__(
            self,
            num_numeric: int,
            num_categorical: int,
            hash_buckets: int,
            embedding_dim: int,
            hidden_dims: list[int],
            dropout: float,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(hash_buckets, embedding_dim) for _ in range(num_categorical)]
        )
        in_dim = num_numeric + num_categorical * embedding_dim
        layers: list[nn.Module] = []
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1)
        return self.mlp(x).squeeze(1)