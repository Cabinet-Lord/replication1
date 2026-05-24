from __future__ import annotations

from dataclasses import dataclass

import torch


MAINLINE_FEATURE_MODE = "degree_label_rw_ego_pattern"
STRUCT_FEATURE_CHOICES = [MAINLINE_FEATURE_MODE]

DEGREE_FEATURE_NAMES = [
    "degree_log",
    "degree_rel",
]

LABEL_FEATURE_NAMES = [
    "label_good_ratio",
    "label_bad_ratio",
    "label_log_good",
    "label_log_bad",
]

RW_FEATURE_NAMES = [
    "rw_bad_2",
    "rw_good_2",
    "rw_bad_ratio_2",
    "rw_bad_3",
    "rw_good_3",
    "rw_bad_ratio_3",
    "rw_bad_5",
    "rw_good_5",
    "rw_bad_ratio_5",
]

EGO_PATTERN_FEATURE_NAMES = [
    "ego_neighbor_degree_mean",
    "ego_neighbor_degree_std",
    "ego_neighbor_degree_max",
    "ego_high_degree_neighbor_ratio",
    "ego_two_hop_path_volume",
    "ego_two_hop_bad_paths",
    "ego_two_hop_bad_ratio",
    "ego_two_hop_good_paths",
    "ego_density",
    "ego_clustering_coefficient",
    "ego_triangle_count",
    "ego_star_score",
]

FEATURE_SCHEMAS = {
    MAINLINE_FEATURE_MODE: [
        *DEGREE_FEATURE_NAMES,
        *LABEL_FEATURE_NAMES,
        *RW_FEATURE_NAMES,
        *EGO_PATTERN_FEATURE_NAMES,
    ],
}

FEATURE_VIEW_SLICES = {
    MAINLINE_FEATURE_MODE: {
        "degree": slice(0, 2),
        "label": slice(2, 6),
        "rw": slice(6, 15),
        "ego": slice(15, 27),
    }
}


def get_feature_schema(kind: str) -> list[str] | None:
    return FEATURE_SCHEMAS.get(kind.lower())


def get_feature_view_slices(kind: str) -> dict[str, slice]:
    try:
        return FEATURE_VIEW_SLICES[kind.lower()]
    except KeyError as exc:
        raise ValueError(f"No feature view slices registered for {kind!r}.") from exc


@dataclass
class _FeatureParts:
    edge_index: torch.Tensor
    num_nodes: int
    total_degree: torch.Tensor
    y: torch.Tensor
    train_mask: torch.Tensor
    device: torch.device
    dtype: torch.dtype
    _label: torch.Tensor | None = None
    _rw: torch.Tensor | None = None
    _ego: torch.Tensor | None = None

    @property
    def degree(self) -> torch.Tensor:
        mean = self.total_degree.mean().clamp_min(1e-12)
        return torch.stack(
            [
                torch.log1p(self.total_degree),
                self.total_degree / mean,
            ],
            dim=1,
        )

    @property
    def label(self) -> torch.Tensor:
        if self._label is None:
            self._label = _label_degree_features(self)
        return self._label

    @property
    def rw(self) -> torch.Tensor:
        if self._rw is None:
            self._rw = _random_walk_label_exposure(self)
        return self._rw

    @property
    def ego(self) -> torch.Tensor:
        if self._ego is None:
            self._ego = _ego_pattern_features(self)
        return self._ego


def build_struct_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    kind: str,
    *,
    y: torch.Tensor | None = None,
    train_mask: torch.Tensor | None = None,
    val_mask: torch.Tensor | None = None,
    test_mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    kind = kind.lower()
    if kind != MAINLINE_FEATURE_MODE:
        raise ValueError(f"Unknown structural feature kind: {kind}. Available: {MAINLINE_FEATURE_MODE}")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    if y is None or train_mask is None:
        raise ValueError(f"{MAINLINE_FEATURE_MODE} requires y and train_mask.")

    output_device = torch.device(device) if device is not None else edge_index.device
    dtype = dtype if torch.is_floating_point(torch.empty((), dtype=dtype)) else torch.float32
    edge_index = edge_index.to(output_device)
    parts = _FeatureParts(
        edge_index=edge_index,
        num_nodes=num_nodes,
        total_degree=_total_degree(edge_index, num_nodes, output_device, dtype),
        y=y.to(output_device),
        train_mask=train_mask.to(output_device).bool(),
        device=output_device,
        dtype=dtype,
    )
    features = torch.cat([parts.degree, parts.label, parts.rw, parts.ego], dim=1)
    features = _standardize_columns(features, train_mask=parts.train_mask)
    return _finalize_features(kind, features)


def _finalize_features(kind: str, features: torch.Tensor) -> torch.Tensor:
    features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    schema = get_feature_schema(kind)
    if schema is not None and len(schema) != features.size(1):
        raise ValueError(
            f"Feature schema for {kind!r} has {len(schema)} columns, "
            f"but built tensor has {features.size(1)} columns."
        )
    if not torch.isfinite(features).all():
        raise ValueError(f"Built features for {kind!r} contain NaN or Inf after cleaning.")
    return features


def _total_degree(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    src, dst = edge_index.long()
    degree = torch.zeros(num_nodes, device=device, dtype=dtype)
    ones = torch.ones(src.numel(), device=device, dtype=dtype)
    degree.index_add_(0, src, ones)
    degree.index_add_(0, dst, ones)
    return degree


def _label_degree_features(parts: _FeatureParts) -> torch.Tensor:
    if parts.y.ndim != 1 or parts.y.numel() != parts.num_nodes:
        raise ValueError(f"y must have shape [{parts.num_nodes}], got {tuple(parts.y.shape)}")
    if parts.train_mask.ndim != 1 or parts.train_mask.numel() != parts.num_nodes:
        raise ValueError(f"train_mask must have shape [{parts.num_nodes}], got {tuple(parts.train_mask.shape)}")

    node_group = torch.full((parts.num_nodes,), 2, device=parts.device, dtype=torch.long)
    node_group[parts.train_mask & (parts.y == 0)] = 0
    node_group[parts.train_mask & (parts.y == 1)] = 1

    receivers, neighbors = _undirected_receivers_neighbors(parts.edge_index)
    neighbor_group = node_group[neighbors]

    counts = torch.zeros((parts.num_nodes, 2), device=parts.device, dtype=parts.dtype)
    for group_id in range(2):
        group_receivers = receivers[neighbor_group == group_id]
        counts[:, group_id].index_add_(0, group_receivers, torch.ones(group_receivers.numel(), device=parts.device, dtype=parts.dtype))

    total = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.cat([counts / total, torch.log1p(counts)], dim=1)


@dataclass(frozen=True)
class _RandomWalkContext:
    receivers: torch.Tensor
    neighbors: torch.Tensor
    weights: torch.Tensor

    @classmethod
    def from_parts(cls, parts: _FeatureParts) -> _RandomWalkContext:
        receivers, neighbors = _undirected_receivers_neighbors(parts.edge_index)
        weights = parts.total_degree[neighbors].clamp_min(1.0).reciprocal().view(-1, 1)
        return cls(receivers=receivers, neighbors=neighbors, weights=weights)

    def step(self, values: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(values)
        out.index_add_(0, self.receivers, values[self.neighbors] * self.weights)
        return out


def _random_walk_label_exposure(
    parts: _FeatureParts,
    steps: tuple[int, ...] = (2, 3, 5),
) -> torch.Tensor:
    bad = (parts.train_mask & (parts.y == 1)).to(dtype=parts.dtype).view(-1, 1)
    good = (parts.train_mask & (parts.y == 0)).to(dtype=parts.dtype).view(-1, 1)
    if float(bad.sum().item()) == 0.0 or float(good.sum().item()) == 0.0:
        raise ValueError(f"{MAINLINE_FEATURE_MODE} requires both positive and negative training nodes.")

    exposures = torch.zeros((parts.num_nodes, len(steps) * 3), device=parts.device, dtype=parts.dtype)
    step_to_col = {step: idx * 3 for idx, step in enumerate(steps)}
    state = torch.cat([bad, good], dim=1)
    context = _RandomWalkContext.from_parts(parts)
    for step in range(1, max(steps) + 1):
        state = context.step(state)
        if step in step_to_col:
            col = step_to_col[step]
            bad_state = state[:, 0:1]
            good_state = state[:, 1:2]
            ratio = bad_state / (bad_state + good_state).clamp_min(1e-12)
            exposures[:, col : col + 3] = torch.cat([bad_state, good_state, ratio], dim=1)
    return exposures


def _ego_pattern_features(parts: _FeatureParts) -> torch.Tensor:
    from scipy.sparse import coo_matrix

    edges = parts.edge_index.detach().cpu().long().numpy()
    row = edges[0]
    col = edges[1]
    mask = row != col
    row = row[mask]
    col = col[mask]
    undirected_row = torch.as_tensor(row, dtype=torch.long)
    undirected_col = torch.as_tensor(col, dtype=torch.long)
    left = torch.minimum(undirected_row, undirected_col).numpy()
    right = torch.maximum(undirected_row, undirected_col).numpy()
    pairs = list({(int(u), int(v)) for u, v in zip(left.tolist(), right.tolist())})
    if pairs:
        unique_edges = torch.as_tensor(pairs, dtype=torch.long)
        row = torch.cat([unique_edges[:, 0], unique_edges[:, 1]]).numpy()
        col = torch.cat([unique_edges[:, 1], unique_edges[:, 0]]).numpy()
    else:
        row = torch.empty(0, dtype=torch.long).numpy()
        col = torch.empty(0, dtype=torch.long).numpy()

    data = torch.ones(len(row), dtype=torch.float32).numpy()
    adjacency = coo_matrix((data, (row, col)), shape=(parts.num_nodes, parts.num_nodes)).tocsr()
    degree = torch.as_tensor(adjacency.sum(axis=1).A1, dtype=parts.dtype)
    safe_degree = degree.clamp_min(1.0)
    degree_np = degree.numpy()

    neighbor_degree_sum = torch.as_tensor(adjacency @ degree_np, dtype=parts.dtype)
    neighbor_degree_sq_sum = torch.as_tensor(adjacency @ (degree_np * degree_np), dtype=parts.dtype)
    neighbor_degree_mean = neighbor_degree_sum / safe_degree
    neighbor_degree_var = (neighbor_degree_sq_sum / safe_degree - neighbor_degree_mean.pow(2)).clamp_min(0.0)
    neighbor_degree_std = torch.sqrt(neighbor_degree_var)
    neighbor_degree_max = torch.zeros(parts.num_nodes, dtype=parts.dtype)
    for node in range(parts.num_nodes):
        start = adjacency.indptr[node]
        end = adjacency.indptr[node + 1]
        if start != end:
            neighbor_degree_max[node] = float(degree_np[adjacency.indices[start:end]].max())

    high_degree_threshold = torch.quantile(degree, 0.90).item() if degree.numel() > 0 else 0.0
    high_degree = (degree >= high_degree_threshold).to(parts.dtype).numpy()
    high_degree_neighbor_ratio = torch.as_tensor(adjacency @ high_degree, dtype=parts.dtype) / safe_degree

    train_cpu = parts.train_mask.detach().cpu().bool()
    y_cpu = parts.y.detach().cpu().long()
    train_bad = (train_cpu & (y_cpu == 1)).to(dtype=parts.dtype).numpy()
    train_good = (train_cpu & (y_cpu == 0)).to(dtype=parts.dtype).numpy()
    one_hop_bad_paths = adjacency @ train_bad
    one_hop_good_paths = adjacency @ train_good
    two_hop_bad_paths = torch.as_tensor(adjacency @ one_hop_bad_paths, dtype=parts.dtype)
    two_hop_good_paths = torch.as_tensor(adjacency @ one_hop_good_paths, dtype=parts.dtype)
    two_hop_path_volume = torch.as_tensor(adjacency @ degree_np, dtype=parts.dtype)
    two_hop_bad_ratio = two_hop_bad_paths / (two_hop_bad_paths + two_hop_good_paths).clamp_min(1.0)

    adjacency_sq = adjacency @ adjacency
    triangle_count = torch.as_tensor(adjacency_sq.multiply(adjacency).sum(axis=1).A1 / 2.0, dtype=parts.dtype)
    possible_neighbor_edges = degree * (degree - 1.0) / 2.0
    ego_density = triangle_count / possible_neighbor_edges.clamp_min(1.0)
    clustering_coefficient = ego_density
    star_score = degree / (triangle_count + 1.0)

    features = torch.stack(
        [
            neighbor_degree_mean,
            neighbor_degree_std,
            neighbor_degree_max,
            high_degree_neighbor_ratio,
            two_hop_path_volume,
            two_hop_bad_paths,
            two_hop_bad_ratio,
            two_hop_good_paths,
            ego_density,
            clustering_coefficient,
            triangle_count,
            star_score,
        ],
        dim=1,
    )
    return features.to(device=parts.device, dtype=parts.dtype)


def _standardize_columns(features: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
    train_mask = train_mask.to(device=features.device).bool()
    if train_mask.ndim != 1 or train_mask.numel() != features.size(0):
        raise ValueError(f"train_mask must have shape [{features.size(0)}], got {tuple(train_mask.shape)}")
    train_features = features[train_mask]
    if train_features.size(0) == 0:
        raise ValueError("train_mask selects no nodes for structural feature standardization")

    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-12)
    return (features - mean) / std


def _undirected_receivers_neighbors(edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    src, dst = edge_index.long()
    keep = src != dst
    src = src[keep]
    dst = dst[keep]
    return torch.cat([src, dst], dim=0), torch.cat([dst, src], dim=0)
