from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F

from src.data_utils import SplitMasks
from src.metrics import compute_metrics, find_best_threshold
from src.models import build_model


def unpack_model_output(output):
    if isinstance(output, tuple):
        return output
    return output, None


def train_model(
    data,
    split: SplitMasks,
    model_name: str,
    *,
    hidden: int = 32,
    lr: float = 0.005,
    epochs: int = 200,
    dropout: float = 0.1,
    weight_decay: float = 5e-4,
    select_metric: str = "auc",
    threshold_metric: str = "gmean",
    log_every: int = 10,
    verbose: bool = False,
) -> dict[str, float]:
    model = build_model(
        model_name=model_name,
        in_feats=data.x.size(1),
        hidden=hidden,
        out_feats=int(data.y.max().item()) + 1,
        dropout=dropout,
    ).to(data.x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_epoch = 0
    best_score = float("-inf")
    best_state = deepcopy(model.state_dict())
    best_val_metrics: dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, _ = unpack_model_output(model(data.x, data.edge_index))
        loss_ce = F.cross_entropy(logits[split.train_mask], data.y[split.train_mask])
        loss = loss_ce
        loss.backward()
        optimizer.step()

        should_eval = epoch == 1 or epoch == epochs or (log_every > 0 and epoch % log_every == 0)
        if should_eval:
            model.eval()
            with torch.no_grad():
                logits_eval, _ = unpack_model_output(model(data.x, data.edge_index))
                val_loss = F.cross_entropy(logits_eval[split.val_mask], data.y[split.val_mask])
                val_metrics = compute_metrics(logits_eval, data.y, split.val_mask)
            score = val_metrics.get(select_metric)
            if score is None:
                available = ", ".join(sorted(val_metrics))
                raise ValueError(f"Unknown select_metric: {select_metric}. Available: {available}")
            if score != score:
                raise ValueError(
                    f"Validation metric '{select_metric}' is NaN at epoch {epoch}. "
                    "Choose a metric that is defined for this split or verify that the validation mask contains both classes."
                )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                best_val_metrics = val_metrics
            if verbose:
                print(
                    f"Epoch {epoch:03d} | "
                    f"Train Loss: {loss.item():.4f} | "
                    f"CE: {loss_ce.item():.4f} | "
                    f"Val Loss: {val_loss.item():.4f} | "
                    f"Val AUC: {val_metrics['auc']:.4f} | "
                    f"Val PR-AUC: {val_metrics['pr_auc']:.4f} | "
                    f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | "
                    f"Val GMean: {val_metrics['gmean']:.4f}"
                )

    model.eval()
    model.load_state_dict(best_state)
    with torch.no_grad():
        logits, _ = unpack_model_output(model(data.x, data.edge_index))
        best_threshold, best_val_threshold_score = find_best_threshold(
            logits,
            data.y,
            split.val_mask,
            metric=threshold_metric,
        )
        test_metrics = compute_metrics(logits, data.y, split.test_mask, threshold=best_threshold)

    test_metrics["best_epoch"] = float(best_epoch)
    test_metrics["best_threshold"] = float(best_threshold)
    test_metrics["threshold_metric"] = threshold_metric
    test_metrics["best_val_threshold_score"] = float(best_val_threshold_score)
    if hasattr(model, "gate_stats"):
        test_metrics.update(model.gate_stats())
    return test_metrics
