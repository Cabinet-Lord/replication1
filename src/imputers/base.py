from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ImputationBatch:
    x_missing: torch.Tensor
    missing_mask: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    edge_index: torch.Tensor | None = None


class BaseImputer(ABC):
    """Base class for feature imputation methods."""

    name: str

    def fit(self, batch: ImputationBatch) -> BaseImputer:
        return self

    @abstractmethod
    def transform(self, batch: ImputationBatch) -> torch.Tensor:
        """Return a full feature matrix with the same shape as batch.x_missing."""
        raise NotImplementedError

    def fit_transform(self, batch: ImputationBatch) -> torch.Tensor:
        self.fit(batch)
        return self.transform(batch)
