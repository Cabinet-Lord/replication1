from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    logits_eval = logits[mask].detach().cpu()
    y_eval = y[mask].detach().cpu()
    probs = F.softmax(logits_eval, dim=1)[:, 1]
    preds = (probs >= threshold).long()

    y_np = y_eval.numpy()
    pred_np = preds.numpy()
    prob_np = probs.numpy()

    auc = float("nan") if len(set(y_np.tolist())) < 2 else roc_auc_score(y_np, prob_np)
    pr_auc = float("nan") if len(set(y_np.tolist())) < 2 else average_precision_score(y_np, prob_np)
    macro_f1 = f1_score(y_np, pred_np, average="macro", zero_division=0)
    fraud_f1 = f1_score(y_np, pred_np, pos_label=1, zero_division=0)
    fraud_precision = precision_score(y_np, pred_np, pos_label=1, zero_division=0)
    fraud_recall = recall_score(y_np, pred_np, pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_np, pred_np, labels=[0, 1]).ravel()
    pred_counts = torch.bincount(preds, minlength=2)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    gmean = math.sqrt(sensitivity * specificity)

    return {
        "auc": float(auc),
        "roc_auc": float(auc),
        "pr_auc": float(pr_auc),
        "threshold": float(threshold),
        "macro_f1": float(macro_f1),
        "fraud_f1": float(fraud_f1),
        "fraud_precision": float(fraud_precision),
        "fraud_recall": float(fraud_recall),
        "gmean": float(gmean),
        "pred_neg": float(pred_counts[0].item()),
        "pred_pos": float(pred_counts[1].item()),
        "prob_pos_min": float(probs.min().item()),
        "prob_pos_max": float(probs.max().item()),
        "prob_pos_mean": float(probs.mean().item()),
    }


def find_best_threshold(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    metric: str = "gmean",
    thresholds: list[float] | None = None,
) -> tuple[float, float]:
    """Select the threshold with the best validation metric."""
    if thresholds is None:
        with torch.no_grad():
            logits_eval = logits[mask].detach().cpu()
            probs = F.softmax(logits_eval, dim=1)[:, 1]
            if probs.numel() == 0:
                raise ValueError("Threshold search mask selects no nodes.")
            quantiles = torch.linspace(0.0, 1.0, steps=101)
            adaptive = torch.quantile(probs, quantiles).tolist()
        fixed = [i / 20 for i in range(2, 19)]
        thresholds = sorted({float(t) for t in [*fixed, *adaptive] if 0.0 <= float(t) <= 1.0})

    best_threshold = 0.5
    best_score = float("-inf")
    for threshold in thresholds:
        metrics = compute_metrics(logits, y, mask, threshold=threshold)
        if metric not in metrics:
            available = ", ".join(sorted(metrics))
            raise ValueError(f"Unknown threshold_metric: {metric}. Available: {available}")
        score = metrics[metric]
        if score != score:
            score = float("-inf")
        if score > best_score:
            best_score = float(score)
            best_threshold = float(threshold)

    return best_threshold, best_score
