from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import SplitMasks, load_dataset
from src.feature_missing import apply_missing_features, summarize_missing
from src.imputers.base import ImputationBatch
from src.imputers.impute import impute as run_imputer
from src.struct_features import build_struct_features
from src.train import train_model


MAINLINE_FEATURE_MODE = "degree_label_rw_ego_pattern"
FIXED_MISSING_RATIO = 0.995
MODEL_CHOICES = [
    "GlobalViewMLP",
    "SelfN1MeanMLP",
    "SelfSameNeighborMLP",
    "GCN",
    "GAT",
    "GraphSAGE",
    "MLP",
]
FEATURE_MODE_CHOICES = [MAINLINE_FEATURE_MODE]
MODEL_FEATURE_MODES = {
    "GlobalViewMLP": {MAINLINE_FEATURE_MODE},
    "SelfN1MeanMLP": {MAINLINE_FEATURE_MODE},
    "SelfSameNeighborMLP": {MAINLINE_FEATURE_MODE},
    "GCN": {MAINLINE_FEATURE_MODE},
    "GAT": {MAINLINE_FEATURE_MODE},
    "GraphSAGE": {MAINLINE_FEATURE_MODE},
    "MLP": {MAINLINE_FEATURE_MODE},
}
STRUCTURAL_MODELS = {
    "GlobalViewMLP",
    "SelfN1MeanMLP",
    "SelfSameNeighborMLP",
}


@dataclass
class FeatureBuildResult:
    data: Any
    split: SplitMasks
    missing_summary: dict[str, int | float]


def validate_model_feature_config(
    model_name: str,
    feature_mode: str,
) -> None:
    allowed_modes = MODEL_FEATURE_MODES.get(model_name)
    if allowed_modes is None:
        allowed_models = ", ".join(MODEL_CHOICES)
        raise ValueError(f"Unsupported mainline model {model_name!r}. Available: {allowed_models}.")
    if feature_mode not in allowed_modes:
        allowed = ", ".join(sorted(allowed_modes))
        raise ValueError(
            f"{model_name} requires feature_mode in {{{allowed}}}, got {feature_mode!r}."
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")
    return torch.device(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SGMN single-run experiment.")
    parser.add_argument("--dataset", type=str, default="tolokers", choices=["tolokers", "reddit", "weibo"])
    parser.add_argument("--data_root", type=str, default="data/raw")
    parser.add_argument("--split_id", type=int, default=0)

    parser.add_argument("--missing_type", type=str, default="entry", choices=["entry", "node"])
    parser.add_argument("--missing_ratio", type=float, default=FIXED_MISSING_RATIO)
    parser.add_argument("--missing_seed", type=int, default=42)

    parser.add_argument("--imputer", type=str, default="zero")
    parser.add_argument(
        "--feature_mode",
        type=str,
        default=MAINLINE_FEATURE_MODE,
        choices=FEATURE_MODE_CHOICES,
    )
    parser.add_argument("--model", type=str, default="GlobalViewMLP", choices=MODEL_CHOICES)

    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--select_metric", type=str, default="auc")
    parser.add_argument("--threshold_metric", type=str, default="gmean", choices=["fraud_f1", "gmean", "macro_f1"])
    parser.add_argument("--log_every", type=int, default=10)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    args = parser.parse_args()
    args.missing_ratio = FIXED_MISSING_RATIO
    if not 0.0 <= args.dropout <= 1.0:
        raise ValueError(f"dropout must be in [0, 1], got {args.dropout}")
    try:
        validate_model_feature_config(args.model, args.feature_mode)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def build_imputed_data(args: argparse.Namespace, device: torch.device):
    result = build_feature_data(
        dataset=args.dataset,
        data_root=args.data_root,
        split_id=args.split_id,
        device=device,
        missing_type=args.missing_type,
        missing_ratio=args.missing_ratio,
        missing_seed=args.missing_seed,
        imputer=args.imputer,
        feature_mode=args.feature_mode,
        model_name=args.model,
    )
    return result.data, result.split


def build_feature_data(
    *,
    dataset: str,
    data_root: str,
    split_id: int,
    device: torch.device,
    missing_type: str,
    missing_ratio: float,
    missing_seed: int,
    imputer: str,
    feature_mode: str,
    model_name: str | None = None,
) -> FeatureBuildResult:
    data, split = load_dataset(
        name=dataset,
        data_root=data_root,
        split_id=split_id,
        device=device,
    )
    x_missing, missing_mask = apply_missing_features(
        data.x,
        split.val_mask,
        split.test_mask,
        missing_type=missing_type,
        missing_ratio=missing_ratio,
        seed=missing_seed,
    )
    missing_summary = summarize_missing(x_missing, missing_mask, split.val_mask, split.test_mask)
    x_imputed = run_imputer(
        ImputationBatch(
            x_missing=x_missing,
            missing_mask=missing_mask,
            train_mask=split.train_mask,
            val_mask=split.val_mask,
            test_mask=split.test_mask,
            edge_index=data.edge_index,
        ),
        imputer,
    )
    if model_name is None or model_name in STRUCTURAL_MODELS:
        data.x = build_struct_features(
            data.edge_index,
            int(data.num_nodes),
            feature_mode,
            y=data.y,
            train_mask=split.train_mask,
            val_mask=split.val_mask,
            test_mask=split.test_mask,
            device=data.x.device,
            dtype=data.x.dtype,
        )
    else:
        data.x = x_imputed
    nan_after_build = int(torch.isnan(data.x).sum().item())
    inf_after_build = int(torch.isinf(data.x).sum().item())
    if nan_after_build > 0 or inf_after_build > 0:
        raise ValueError(
            f"Invalid built features: nan_after_build={nan_after_build}, "
            f"inf_after_build={inf_after_build}"
        )
    return FeatureBuildResult(data=data, split=split, missing_summary=missing_summary)


def print_config(args: argparse.Namespace, model_name: str) -> None:
    missing_pct = args.missing_ratio * 100
    print(
        f"[Config] {args.dataset} | "
        f"split={args.split_id} | "
        f"{args.missing_type}@{missing_pct:.1f}% | "
        f"feature_mode={args.feature_mode} | "
        f"{args.imputer} | "
        f"{model_name} | "
        f"lr={args.lr} | "
        f"dropout={args.dropout} | "
        f"weight_decay={args.weight_decay} | "
        f"select_metric={args.select_metric} | "
        f"threshold_metric={args.threshold_metric}"
    )


def print_result(metrics: dict[str, float]) -> None:
    threshold_metric_label = {
        "fraud_f1": "Val-Fraud-F1",
        "gmean": "Val-GMean",
        "macro_f1": "Val-Macro-F1",
    }.get(metrics["threshold_metric"], f"Val-{metrics['threshold_metric']}")
    print(
        f"[Result] "
        f"AUC={metrics['auc'] * 100:.2f} | "
        f"PR-AUC={metrics['pr_auc'] * 100:.2f} | "
        f"Macro-F1={metrics['macro_f1'] * 100:.2f} | "
        f"GMean={metrics['gmean'] * 100:.2f} | "
        f"Threshold={metrics['threshold']:.2f} | "
        f"{threshold_metric_label}={metrics['best_val_threshold_score'] * 100:.2f} | "
        f"Fraud-F1={metrics['fraud_f1'] * 100:.2f} | "
        f"Fraud-Precision={metrics['fraud_precision'] * 100:.2f} | "
        f"Fraud-Recall={metrics['fraud_recall'] * 100:.2f}"
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    model_names = [args.model]

    data, split = build_imputed_data(args, device)

    for model_name in model_names:
        print_config(args, model_name)
        metrics = train_model(
            data,
            split,
            model_name=model_name,
            hidden=args.hidden,
            lr=args.lr,
            epochs=args.epochs,
            dropout=args.dropout,
            weight_decay=args.weight_decay,
            select_metric=args.select_metric,
            threshold_metric=args.threshold_metric,
            log_every=args.log_every,
            verbose=True,
        )
        print_result(metrics)


if __name__ == "__main__":
    main()
