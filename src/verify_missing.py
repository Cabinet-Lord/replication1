from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

os.environ.setdefault("DGLBACKEND", "pytorch")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import load_dataset
from src.feature_missing import apply_missing_features, summarize_missing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify val/test-only feature masking logic.")
    parser.add_argument("--dataset", type=str, default="tolokers", choices=["tolokers", "reddit", "weibo"])
    parser.add_argument("--data_root", type=str, default="data/raw")
    parser.add_argument("--split_id", type=int, default=0)
    parser.add_argument("--missing_ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def assert_close(value: float, expected: float, tolerance: float, label: str) -> None:
    if abs(value - expected) > tolerance:
        raise AssertionError(f"{label}: expected {expected:.6f} +/- {tolerance:.6f}, got {value:.6f}")


def verify_common(
    *,
    missing_type: str,
    x: torch.Tensor,
    x_missing: torch.Tensor,
    missing_mask: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
) -> dict[str, int | float | bool]:
    target_mask = val_mask | test_mask
    non_target_mask = ~target_mask
    nan_mask = torch.isnan(x_missing)

    if missing_mask[train_mask].any():
        raise AssertionError(f"{missing_type}: train rows contain masked entries.")
    if missing_mask[non_target_mask].any():
        raise AssertionError(f"{missing_type}: non-val/test rows contain masked entries.")
    if not torch.equal(nan_mask, missing_mask):
        mismatch_count = int((nan_mask != missing_mask).sum().item())
        raise AssertionError(f"{missing_type}: NaN positions differ from missing_mask at {mismatch_count} entries.")
    if not torch.equal(x_missing[~missing_mask], x[~missing_mask]):
        raise AssertionError(f"{missing_type}: unmasked feature values changed.")

    return summarize_missing(x_missing, missing_mask, val_mask, test_mask)


def verify_entry(
    x: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    missing_ratio: float,
    seed: int,
) -> dict[str, int | float | bool]:
    x_missing, missing_mask = apply_missing_features(
        x,
        val_mask,
        test_mask,
        missing_type="entry",
        missing_ratio=missing_ratio,
        seed=seed,
    )
    summary = verify_common(
        missing_type="entry",
        x=x,
        x_missing=x_missing,
        missing_mask=missing_mask,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    assert_close(
        float(summary["actual_missing_ratio_on_target"]),
        missing_ratio,
        tolerance=0.02,
        label="entry actual_missing_ratio_on_target",
    )
    return summary


def verify_node(
    x: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    missing_ratio: float,
    seed: int,
) -> dict[str, int | float | bool]:
    x_missing, missing_mask = apply_missing_features(
        x,
        val_mask,
        test_mask,
        missing_type="node",
        missing_ratio=missing_ratio,
        seed=seed,
    )
    summary = verify_common(
        missing_type="node",
        x=x,
        x_missing=x_missing,
        missing_mask=missing_mask,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

    target_mask = val_mask | test_mask
    target_node_missing = missing_mask[target_mask].all(dim=1)
    target_node_partial = missing_mask[target_mask].any(dim=1) & ~target_node_missing
    if target_node_partial.any():
        raise AssertionError("node: found partially masked target nodes.")

    expected_missing_nodes = round(int(target_mask.sum().item()) * missing_ratio)
    actual_missing_nodes = int(target_node_missing.sum().item())
    if actual_missing_nodes != expected_missing_nodes:
        raise AssertionError(
            f"node: expected {expected_missing_nodes} masked nodes, got {actual_missing_nodes}."
        )

    assert_close(
        float(summary["actual_missing_ratio_on_target"]),
        missing_ratio,
        tolerance=1.0 / max(1, int(target_mask.sum().item())),
        label="node actual_missing_ratio_on_target",
    )
    summary["num_missing_target_nodes"] = actual_missing_nodes
    return summary


def print_summary(title: str, summary: dict[str, int | float | bool]) -> None:
    print(f"\n[{title}]")
    for key, value in summary.items():
        print(f"{key}: {value}")


def main() -> None:
    args = parse_args()
    data, split = load_dataset(args.dataset, args.data_root, args.split_id, device="cpu")
    print(
        f"Loaded {args.dataset} split={args.split_id}: "
        f"x={tuple(data.x.shape)}, train={int(split.train_mask.sum())}, "
        f"val={int(split.val_mask.sum())}, test={int(split.test_mask.sum())}"
    )

    entry_summary = verify_entry(
        data.x,
        split.train_mask,
        split.val_mask,
        split.test_mask,
        args.missing_ratio,
        args.seed,
    )
    print_summary("entry-level", entry_summary)

    node_summary = verify_node(
        data.x,
        split.train_mask,
        split.val_mask,
        split.test_mask,
        args.missing_ratio,
        args.seed,
    )
    print_summary("node-level", node_summary)

    print("\nAll missing-feature checks passed.")


if __name__ == "__main__":
    main()
