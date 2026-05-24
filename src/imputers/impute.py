from __future__ import annotations

import torch

from src.imputers.base import ImputationBatch
from src.imputers.registry import build_imputer


def impute(batch: ImputationBatch, imputer_name: str, **kwargs) -> torch.Tensor:
    """Run an imputer and return a full feature matrix ready for model input."""
    _validate_batch(batch)

    imputer = build_imputer(imputer_name, **kwargs)
    candidate = imputer.fit_transform(batch)

    if candidate.shape != batch.x_missing.shape:
        raise ValueError(
            f"Imputer '{imputer_name}' returned shape {tuple(candidate.shape)}, "
            f"expected {tuple(batch.x_missing.shape)}"
        )

    x_filled = batch.x_missing.clone()
    x_filled[batch.missing_mask] = candidate[batch.missing_mask]

    if torch.isnan(x_filled).any() or torch.isinf(x_filled).any():
        raise ValueError(f"Imputer '{imputer_name}' returned NaN or Inf after filling")

    if not torch.equal(x_filled[~batch.missing_mask], batch.x_missing[~batch.missing_mask]):
        raise ValueError(f"Imputer '{imputer_name}' changed observed feature values")

    return x_filled


def _validate_batch(batch: ImputationBatch) -> None:
    if batch.x_missing.ndim != 2:
        raise ValueError(f"x_missing must be 2D, got shape {tuple(batch.x_missing.shape)}")
    if batch.missing_mask.shape != batch.x_missing.shape:
        raise ValueError(
            f"missing_mask shape {tuple(batch.missing_mask.shape)} does not match "
            f"x_missing shape {tuple(batch.x_missing.shape)}"
        )
    if batch.missing_mask.dtype != torch.bool:
        raise TypeError(f"missing_mask must be torch.bool, got {batch.missing_mask.dtype}")

    num_nodes = batch.x_missing.size(0)
    for name, mask in (
        ("train_mask", batch.train_mask),
        ("val_mask", batch.val_mask),
        ("test_mask", batch.test_mask),
    ):
        if mask.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {tuple(mask.shape)}")
        if mask.numel() != num_nodes:
            raise ValueError(f"{name} length {mask.numel()} does not match num_nodes {num_nodes}")

    if batch.edge_index is not None:
        if batch.edge_index.ndim != 2 or batch.edge_index.size(0) != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(batch.edge_index.shape)}")
