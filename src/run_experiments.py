from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any

os.environ.setdefault("DGLBACKEND", "pytorch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.main import (
    FIXED_MISSING_RATIO,
    MAINLINE_FEATURE_MODE,
    MODEL_CHOICES,
    build_feature_data,
    resolve_device,
    set_seed,
    validate_model_feature_config,
)
from src.train import train_model


SEEDS = (0, 1, 2, 3, 4)
DETAIL_COLUMNS = [
    "dataset",
    "model",
    "imputer",
    "missing_type",
    "missing_ratio",
    "seed",
    "roc_auc",
    "pr_auc",
    "macro_f1",
    "fraud_f1",
    "fraud_precision",
    "fraud_recall",
    "gmean",
    "best_epoch",
    "best_threshold",
]
SUMMARY_METRICS = [
    "roc_auc",
    "pr_auc",
    "macro_f1",
    "fraud_f1",
    "fraud_precision",
    "fraud_recall",
    "gmean",
    "best_epoch",
    "best_threshold",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed fraud detection experiments.")
    parser.add_argument("--dataset", type=str, required=True, choices=["tolokers", "reddit", "weibo"])
    parser.add_argument("--model", type=str, required=True, choices=MODEL_CHOICES)
    parser.add_argument("--imputer", type=str, default="zero")
    parser.add_argument("--missing_ratio", type=float, default=FIXED_MISSING_RATIO)
    parser.add_argument("--missing_type", type=str, default="entry", choices=["entry", "node"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--data_root", type=str, default="data/raw")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--feature_mode", type=str, default=MAINLINE_FEATURE_MODE)
    parser.add_argument("--select_metric", type=str, default="auc")
    parser.add_argument("--threshold_metric", type=str, default="gmean", choices=["fraud_f1", "gmean", "macro_f1"])
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in SEEDS))

    args = parser.parse_args()
    if not 0.0 <= args.missing_ratio <= 1.0:
        raise ValueError(f"missing_ratio must be in [0, 1], got {args.missing_ratio}")
    if not 0.0 <= args.dropout <= 1.0:
        raise ValueError(f"dropout must be in [0, 1], got {args.dropout}")
    validate_model_feature_config(args.model, args.feature_mode)
    args.seeds = parse_seeds(args.seeds)
    return args


def parse_seeds(value: str) -> list[int]:
    seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def run_one_seed(args: argparse.Namespace, seed: int, device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    result = build_feature_data(
        dataset=args.dataset,
        data_root=args.data_root,
        split_id=args.split_id,
        device=device,
        missing_type=args.missing_type,
        missing_ratio=args.missing_ratio,
        missing_seed=seed,
        imputer=args.imputer,
        feature_mode=args.feature_mode,
        model_name=args.model,
    )
    metrics = train_model(
        result.data,
        result.split,
        model_name=args.model,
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
    row: dict[str, Any] = {
        "dataset": args.dataset,
        "model": args.model,
        "imputer": args.imputer,
        "missing_type": args.missing_type,
        "missing_ratio": args.missing_ratio,
        "seed": seed,
    }
    for metric in DETAIL_COLUMNS:
        if metric in row:
            continue
        row[metric] = metric_value(metrics, metric)
    return row


def metric_value(metrics: dict[str, float], metric: str) -> float:
    if metric == "best_threshold":
        return float(metrics.get("best_threshold", metrics["threshold"]))
    return float(metrics[metric])


def build_summary_row(args: argparse.Namespace, rows: list[dict[str, Any]]) -> dict[str, str]:
    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "imputer": args.imputer,
        "missing_type": args.missing_type,
        "missing_ratio": f"{args.missing_ratio:.6f}",
    }
    for metric in SUMMARY_METRICS:
        values = [float(row[metric]) for row in rows]
        metric_mean = mean(values)
        metric_std = stdev(values) if len(values) > 1 else 0.0
        summary[metric] = format_mean_std(metric_mean, metric_std)
    return summary


def format_mean_std(metric_mean: float, metric_std: float) -> str:
    if math.isnan(metric_mean) or math.isnan(metric_std):
        return "nan±nan"
    return f"{metric_mean:.6f}±{metric_std:.6f}"


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def result_paths(args: argparse.Namespace, results_dir: Path) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = (
        f"{args.dataset}_{args.model}_{args.imputer}_"
        f"{args.missing_type}_{args.missing_ratio:g}_{timestamp}"
    )
    config_dir = results_dir / args.imputer / args.dataset
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / f"{stem}.csv", config_dir / f"{stem}_summary.csv"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        print(f"\n[Run] dataset={args.dataset} model={args.model} imputer={args.imputer} seed={seed}")
        rows.append(run_one_seed(args, seed, device))

    detail_path, summary_path = result_paths(args, results_dir)
    write_csv(detail_path, rows, DETAIL_COLUMNS)
    summary_columns = DETAIL_COLUMNS[:5] + SUMMARY_METRICS
    write_csv(summary_path, [build_summary_row(args, rows)], summary_columns)

    print(f"\nSaved detail CSV: {detail_path}")
    print(f"Saved summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
