from __future__ import annotations

import torch


def build_val_test_mask(
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    *,
    num_nodes: int | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the nodes eligible for feature masking: validation or test nodes."""
    if device is not None:
        val_mask = val_mask.to(device=device)
        test_mask = test_mask.to(device=device)

    val_mask = val_mask.bool()
    test_mask = test_mask.bool()

    if val_mask.ndim != 1:
        raise ValueError(f"val_mask must be 1D, got shape {tuple(val_mask.shape)}")
    if test_mask.ndim != 1:
        raise ValueError(f"test_mask must be 1D, got shape {tuple(test_mask.shape)}")
    if val_mask.shape != test_mask.shape:
        raise ValueError(
            f"val_mask and test_mask must have the same shape, "
            f"got {tuple(val_mask.shape)} and {tuple(test_mask.shape)}"
        )
    if num_nodes is not None and val_mask.numel() != num_nodes:
        raise ValueError(f"mask length {val_mask.numel()} does not match num_nodes {num_nodes}")

    return val_mask | test_mask


def apply_missing_features(
    x: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    missing_type: str,
    missing_ratio: float,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create missing features on val/test nodes while keeping train nodes unchanged."""
    missing_type = missing_type.lower()
    if missing_type not in {"entry", "node"}:
        raise ValueError(f"missing_type must be 'entry' or 'node', got {missing_type}")
    if not 0.0 <= missing_ratio <= 1.0:
        raise ValueError(f"missing_ratio must be in [0, 1], got {missing_ratio}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got shape {tuple(x.shape)}")
    if not torch.is_floating_point(x):
        raise TypeError("x must be floating point because missing values are represented by NaN")

    num_nodes, num_features = x.shape
    target_mask = build_val_test_mask(
        val_mask,
        test_mask,
        num_nodes=num_nodes,
        device=x.device,
    )

    x_missing = x.clone()
    missing_mask = torch.zeros_like(x_missing, dtype=torch.bool)
    target_nodes = target_mask.nonzero(as_tuple=False).flatten()

    if target_nodes.numel() == 0 or missing_ratio == 0.0:
        return x_missing, missing_mask

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    if missing_type == "entry":
        local_missing_mask = torch.rand(
            target_nodes.numel(),
            num_features,
            generator=generator,
            device="cpu",
        ).to(device=x.device) < missing_ratio

        x_missing[target_nodes] = x_missing[target_nodes].masked_fill(
            local_missing_mask,
            float("nan"),
        )
        missing_mask[target_nodes] = local_missing_mask
    else:
        num_target_nodes = target_nodes.numel()
        num_missing_nodes = int(round(num_target_nodes * missing_ratio))
        if num_missing_nodes == 0:
            return x_missing, missing_mask

        perm = torch.randperm(num_target_nodes, generator=generator, device="cpu").to(x.device)
        selected_nodes = target_nodes[perm[:num_missing_nodes]]

        x_missing[selected_nodes, :] = float("nan")
        missing_mask[selected_nodes, :] = True

    return x_missing, missing_mask


def summarize_missing(
    x_missing: torch.Tensor,
    missing_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
) -> dict[str, int | float | bool]:
    """Summarize missingness and verify that non-val/test entries were not masked."""
    if x_missing.ndim != 2:
        raise ValueError(f"x_missing must be 2D, got shape {tuple(x_missing.shape)}")
    if missing_mask.shape != x_missing.shape:
        raise ValueError(
            f"missing_mask shape {tuple(missing_mask.shape)} does not match "
            f"x_missing shape {tuple(x_missing.shape)}"
        )

    num_nodes, num_features = x_missing.shape
    target_mask = build_val_test_mask(
        val_mask,
        test_mask,
        num_nodes=num_nodes,
        device=x_missing.device,
    )

    target_entry_mask = target_mask[:, None].expand_as(missing_mask)
    non_target_entry_mask = ~target_entry_mask

    num_target_nodes = int(target_mask.sum().item())
    num_target_entries = num_target_nodes * num_features
    num_missing_entries = int(missing_mask.sum().item())
    num_target_missing_entries = int(missing_mask[target_entry_mask].sum().item())
    num_non_target_missing_entries = int(missing_mask[non_target_entry_mask].sum().item())
    nan_mask = torch.isnan(x_missing)

    return {
        "num_val_nodes": int(val_mask.bool().sum().item()),
        "num_test_nodes": int(test_mask.bool().sum().item()),
        "num_target_nodes": num_target_nodes,
        "num_features": num_features,
        "num_target_entries": num_target_entries,
        "num_missing_entries": num_missing_entries,
        "num_target_missing_entries": num_target_missing_entries,
        "num_non_target_missing_entries": num_non_target_missing_entries,
        "actual_missing_ratio_on_target": (
            num_target_missing_entries / num_target_entries if num_target_entries > 0 else 0.0
        ),
        "nan_count": int(nan_mask.sum().item()),
        "missing_mask_matches_nan": bool(torch.equal(nan_mask, missing_mask)),
    }
