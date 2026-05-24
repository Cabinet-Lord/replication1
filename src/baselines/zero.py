from __future__ import annotations

from src.imputers.base import BaseImputer, ImputationBatch
from src.imputers.registry import register_imputer


class ZeroBaseline(BaseImputer):
    """Fill missing feature values with zero."""

    def transform(self, batch: ImputationBatch):
        x_filled = batch.x_missing.clone()
        x_filled[batch.missing_mask] = 0.0
        return x_filled


register_imputer("zero", ZeroBaseline)
