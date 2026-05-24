from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from dgl.data.utils import load_graphs
from torch_geometric.data import Data


@dataclass(frozen=True)
class SplitMasks:
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


REQUIRED_NODE_FIELDS = (
    "feature",
    "label",
    "train_masks",
    "val_masks",
    "test_masks",
)


def get_dataset_path(name: str, data_root: str | Path = "data/raw") -> Path:
    """Return the raw DGL graph file path for a supported dataset name."""
    name = name.lower()
    data_root = Path(data_root)

    if name == "tolokers":
        path = data_root / "tolokers"
    elif name == "reddit":
        path = data_root / "reddit"
    elif name == "weibo":
        path = data_root / "weibo"
    else:
        raise ValueError(f"Unsupported dataset: {name}. Supported: tolokers, reddit, weibo")

    if path.is_dir():
        nested_path = path / name
        if nested_path.exists():
            path = nested_path

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    return path


def load_dgl_graph(path: str | Path):
    """Load one graph from a DGL binary graph file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DGL graph file not found: {path}")

    graphs, meta = load_graphs(str(path))
    if len(graphs) != 1:
        raise ValueError(f"Expected 1 graph in {path}, got {len(graphs)}.")

    return graphs[0]


def dgl_to_pyg(g) -> Data:
    """Convert a DGLGraph to a PyTorch Geometric Data object."""
    for key in REQUIRED_NODE_FIELDS:
        if key not in g.ndata:
            raise KeyError(f"Missing required node field: g.ndata['{key}']")

    src, dst = g.edges()
    edge_index = torch.stack([src.long(), dst.long()], dim=0)

    data = Data(
        x=g.ndata["feature"].float(),
        edge_index=edge_index,
        y=g.ndata["label"].long().view(-1),
        num_nodes=g.num_nodes(),
    )
    data.train_masks = g.ndata["train_masks"].bool()
    data.val_masks = g.ndata["val_masks"].bool()
    data.test_masks = g.ndata["test_masks"].bool()

    if "count" in g.edata:
        data.edge_count = g.edata["count"].float().view(-1)

    validate_pyg_data(data)
    return data


def load_dgl_as_pyg(path: str | Path, device: str | torch.device = "cpu") -> Data:
    """Load a DGL graph file and return a PyG Data object on the target device."""
    data = dgl_to_pyg(load_dgl_graph(path))
    return data.to(device)


def get_split_masks(data: Data, split_id: int = 0) -> SplitMasks:
    """Return train/val/test masks for one split from [num_nodes, num_splits] masks."""
    for key in ("train_masks", "val_masks", "test_masks"):
        if not hasattr(data, key):
            raise AttributeError(f"data has no attribute '{key}'")

    mask_shapes = {tuple(getattr(data, key).shape) for key in ("train_masks", "val_masks", "test_masks")}
    if len(mask_shapes) != 1:
        raise ValueError(f"train/val/test masks have inconsistent shapes: {sorted(mask_shapes)}")

    if data.train_masks.ndim != 2:
        raise ValueError(f"Expected masks to be 2D, got shape {tuple(data.train_masks.shape)}")

    num_splits = data.train_masks.size(1)
    if split_id < 0 or split_id >= num_splits:
        raise ValueError(f"split_id must be in [0, {num_splits - 1}], got {split_id}")

    split = SplitMasks(
        train_mask=data.train_masks[:, split_id].bool(),
        val_mask=data.val_masks[:, split_id].bool(),
        test_mask=data.test_masks[:, split_id].bool(),
    )

    if (split.train_mask & split.val_mask).any():
        raise ValueError(f"Split {split_id}: train and val masks overlap.")
    if (split.train_mask & split.test_mask).any():
        raise ValueError(f"Split {split_id}: train and test masks overlap.")
    if (split.val_mask & split.test_mask).any():
        raise ValueError(f"Split {split_id}: val and test masks overlap.")

    covered = split.train_mask | split.val_mask | split.test_mask
    if int(covered.sum()) != data.num_nodes:
        raise ValueError(
            f"Split {split_id}: masks cover {int(covered.sum())} nodes, "
            f"but data has {data.num_nodes} nodes."
        )

    return split


def load_dataset(
    name: str,
    data_root: str | Path = "data/raw",
    split_id: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[Data, SplitMasks]:
    """Load a supported dataset as PyG Data plus one split's masks."""
    path = get_dataset_path(name=name, data_root=data_root)
    data = dgl_to_pyg(load_dgl_graph(path))
    split = get_split_masks(data, split_id=split_id)

    data = data.to(device)
    split = SplitMasks(
        train_mask=split.train_mask.to(device),
        val_mask=split.val_mask.to(device),
        test_mask=split.test_mask.to(device),
    )

    return data, split


def validate_pyg_data(data: Data, split_id: int = 0) -> None:
    """Raise an exception if a converted PyG Data object violates expected invariants."""
    if data.num_nodes is None:
        raise ValueError("data.num_nodes is not set")
    if data.x.ndim != 2:
        raise ValueError(f"data.x should be 2D, got {data.x.ndim}D")
    if data.x.size(0) != data.num_nodes:
        raise ValueError(f"data.x rows should equal num_nodes, got {data.x.size(0)}")
    if data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError(f"data.edge_index should have shape [2, E], got {tuple(data.edge_index.shape)}")
    if data.edge_index.dtype != torch.long:
        raise TypeError(f"data.edge_index should be torch.long, got {data.edge_index.dtype}")
    if data.y.ndim != 1 or data.y.size(0) != data.num_nodes:
        raise ValueError(f"data.y should have shape [num_nodes], got {tuple(data.y.shape)}")

    labels = set(torch.unique(data.y.cpu()).tolist())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels {{0, 1}}, got {sorted(labels)}")

    if torch.isnan(data.x).any() or torch.isinf(data.x).any():
        raise ValueError("data.x contains NaN or Inf")

    num_nodes = data.num_nodes
    for key in ("train_masks", "val_masks", "test_masks"):
        mask = getattr(data, key)
        if mask.ndim != 2:
            raise ValueError(f"data.{key} should be 2D, got {mask.ndim}D")
        if mask.size(0) != num_nodes:
            raise ValueError(f"data.{key} first dimension should equal num_nodes")
        if mask.size(1) != 20:
            raise ValueError(f"data.{key} should have 20 splits, got {mask.size(1)}")
        if mask.dtype != torch.bool:
            raise TypeError(f"data.{key} should be torch.bool, got {mask.dtype}")

    if hasattr(data, "edge_count") and data.edge_count.size(0) != data.edge_index.size(1):
        raise ValueError("data.edge_count length should equal number of edges")

    get_split_masks(data, split_id)


def check_pyg_data(data: Data, split_id: int = 0) -> None:
    """Print a compact report for a converted PyG Data object."""
    validate_pyg_data(data, split_id=split_id)

    print(data)
    print("x:", tuple(data.x.shape), data.x.dtype, data.x.device)
    print("edge_index:", tuple(data.edge_index.shape), data.edge_index.dtype, data.edge_index.device)
    print("y:", tuple(data.y.shape), data.y.dtype, data.y.device)
    print("train_masks:", tuple(data.train_masks.shape), data.train_masks.dtype)
    print("val_masks:", tuple(data.val_masks.shape), data.val_masks.dtype)
    print("test_masks:", tuple(data.test_masks.shape), data.test_masks.dtype)

    if hasattr(data, "edge_count"):
        print("edge_count:", tuple(data.edge_count.shape), data.edge_count.dtype)

    split = get_split_masks(data, split_id)
    print(f"\n[Split {split_id}]")
    print("train:", int(split.train_mask.sum()))
    print("val:", int(split.val_mask.sum()))
    print("test:", int(split.test_mask.sum()))
    print("train & val overlap:", int((split.train_mask & split.val_mask).sum()))
    print("train & test overlap:", int((split.train_mask & split.test_mask).sum()))
    print("val & test overlap:", int((split.val_mask & split.test_mask).sum()))
    print("covered nodes:", int((split.train_mask | split.val_mask | split.test_mask).sum()))
    print("num_nodes:", data.num_nodes)

    print("\n[Feature check]")
    print("NaN:", int(torch.isnan(data.x).sum()))
    print("Inf:", int(torch.isinf(data.x).sum()))

    print("\n[Label distribution]")
    labels, counts = torch.unique(data.y, return_counts=True)
    for label, count in zip(labels.tolist(), counts.tolist()):
        print(f"label {label}: {count}, ratio={count / data.num_nodes:.6f}")
