from __future__ import annotations

import torch
from sklearn.impute import KNNImputer as SklearnKNNImputer

from src.imputers.base import BaseImputer, ImputationBatch
from src.imputers.registry import register_imputer


class KNNImputer(BaseImputer):
    """Fill missing feature values with sklearn KNNImputer."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def transform(self, batch: ImputationBatch) -> torch.Tensor:
        train_mask = batch.train_mask.to(device=batch.x_missing.device).bool()
        if train_mask.ndim != 1 or train_mask.numel() != batch.x_missing.size(0):
            raise ValueError(
                f"train_mask must have shape [{batch.x_missing.size(0)}], got {tuple(train_mask.shape)}"
            )
        if int(train_mask.sum().item()) == 0:
            raise ValueError("KNN imputer requires at least one training node")

        x_np = batch.x_missing.detach().cpu().numpy()
        train_np = batch.x_missing[train_mask].detach().cpu().numpy()
        imputer = SklearnKNNImputer(n_neighbors=self.n_neighbors)
        imputer.fit(train_np)
        x_imputed_np = imputer.transform(x_np)
        return torch.from_numpy(x_imputed_np).to(
            device=batch.x_missing.device,
            dtype=batch.x_missing.dtype,
        )


register_imputer("knn", KNNImputer)
