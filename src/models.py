from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.nn.models import GAT, GCN, MLP as PyGMLP, GraphSAGE

from src.struct_features import get_feature_view_slices


MAINLINE_FEATURE_MODE = "degree_label_rw_ego_pattern"


class FourViewEncoder(torch.nn.Module):
    def __init__(self, in_feats: int, dropout: float = 0.5, branch_dim: int = 8) -> None:
        super().__init__()
        self.view_slices = get_feature_view_slices(MAINLINE_FEATURE_MODE)
        expected_dim = self.view_slices["ego"].stop
        if in_feats != expected_dim:
            raise ValueError(
                f"FourViewEncoder expects {MAINLINE_FEATURE_MODE} features with {expected_dim} columns, got {in_feats}."
            )
        self.degree_proj = _branch(2, branch_dim, dropout)
        self.label_proj = _branch(4, branch_dim, dropout)
        self.rw_proj = _branch(9, branch_dim, dropout)
        self.ego_proj = _branch(12, branch_dim, dropout)
        alpha_init = torch.as_tensor([0.05, 0.10, 0.40, 0.45], dtype=torch.float32)
        self.alpha_logits = torch.nn.Parameter(alpha_init.log())
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (self.degree_proj, self.label_proj, self.rw_proj, self.ego_proj):
            _reset_linear_layers(module)

    def alpha(self) -> torch.Tensor:
        return F.softmax(self.alpha_logits, dim=0)

    def encode_views(self, x: torch.Tensor) -> torch.Tensor:
        degree = self.degree_proj(x[:, self.view_slices["degree"]])
        label = self.label_proj(x[:, self.view_slices["label"]])
        rw = self.rw_proj(x[:, self.view_slices["rw"]])
        ego = self.ego_proj(x[:, self.view_slices["ego"]])
        return torch.stack([degree, label, rw, ego], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        views = self.encode_views(x)
        alpha = self.alpha()
        return (alpha.view(1, -1, 1) * views).sum(dim=1)

    def gate_stats(self) -> dict[str, float]:
        alpha = self.alpha().detach().cpu()
        names = ("degree", "label", "rw", "ego")
        stats: dict[str, float] = {}
        for idx, name in enumerate(names):
            value = float(alpha[idx].item())
            stats[f"gate_{name}_mean"] = value
            stats[f"gate_{name}_std"] = 0.0
            stats[f"gate_{name}_min"] = value
            stats[f"gate_{name}_max"] = value
        return stats


class GlobalViewMLP(torch.nn.Module):
    def __init__(
        self,
        in_feats: int,
        hidden: int,
        out_feats: int,
        dropout: float = 0.5,
        branch_dim: int = 8,
    ) -> None:
        super().__init__()
        self.encoder = FourViewEncoder(in_feats, dropout=dropout, branch_dim=branch_dim)
        self.classifier = _classifier(branch_dim, hidden, out_feats, dropout)
        _reset_linear_layers(self.classifier)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encoder(x)
        return self.classifier(embedding), embedding

    def gate_stats(self) -> dict[str, float]:
        return self.encoder.gate_stats()


class NeighborAblationMLP(torch.nn.Module):
    def __init__(
        self,
        in_feats: int,
        hidden: int,
        out_feats: int,
        *,
        mode: str,
        dropout: float = 0.5,
        branch_dim: int = 8,
    ) -> None:
        super().__init__()
        if mode not in {"mean", "same"}:
            raise ValueError(f"Unknown NeighborAblationMLP mode: {mode}")
        self.mode = mode
        self.encoder = FourViewEncoder(in_feats, dropout=dropout, branch_dim=branch_dim)
        self.classifier = _classifier(branch_dim * 2, hidden, out_feats, dropout)
        _reset_linear_layers(self.classifier)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_self = self.encoder(x)
        if self.mode == "mean":
            h_neighbor = neighbor_mean(h_self, edge_index)
        else:
            h_neighbor = same_neighbor_mean(h_self, edge_index)
        embedding = torch.cat([h_self, h_neighbor], dim=1)
        return self.classifier(embedding), embedding

    def gate_stats(self) -> dict[str, float]:
        return self.encoder.gate_stats()


class PyGClassifier(torch.nn.Module):
    def __init__(
        self,
        model_name: str,
        in_feats: int,
        hidden: int,
        out_feats: int,
        dropout: float = 0.5,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if model_name == "GCN":
            self.model = GCN(
                in_channels=in_feats,
                hidden_channels=hidden,
                out_channels=out_feats,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.uses_edges = True
        elif model_name == "GAT":
            self.model = GAT(
                in_channels=in_feats,
                hidden_channels=hidden,
                out_channels=out_feats,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.uses_edges = True
        elif model_name == "GraphSAGE":
            self.model = GraphSAGE(
                in_channels=in_feats,
                hidden_channels=hidden,
                out_channels=out_feats,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.uses_edges = True
        elif model_name == "MLP":
            self.model = PyGMLP(
                in_channels=in_feats,
                hidden_channels=hidden,
                out_channels=out_feats,
                num_layers=num_layers,
                dropout=dropout,
            )
            self.uses_edges = False
        else:
            raise ValueError(f"Unknown PyG model: {model_name}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        if self.uses_edges:
            if edge_index is None:
                raise ValueError("edge_index is required for graph neural network models.")
            return self.model(x, edge_index)
        return self.model(x)


def neighbor_mean(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    receivers, neighbors = _undirected_receivers_neighbors(edge_index)
    out = h.new_zeros(h.shape)
    out.index_add_(0, receivers, h[neighbors])
    degree = h.new_zeros(h.size(0), 1)
    degree.index_add_(0, receivers, h.new_ones(receivers.numel(), 1))
    return out / degree.clamp_min(1.0)


def same_neighbor_mean(h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    receivers, neighbors = _undirected_receivers_neighbors(edge_index)
    sim = F.cosine_similarity(h[neighbors], h[receivers], dim=1, eps=1e-8)

    sim_mean = h.new_zeros(h.size(0))
    sim_mean.index_add_(0, receivers, sim)
    degree = h.new_zeros(h.size(0))
    degree.index_add_(0, receivers, h.new_ones(receivers.numel()))
    sim_mean = sim_mean / degree.clamp_min(1.0)

    keep = sim >= sim_mean[receivers]
    out = h.new_zeros(h.shape)
    if int(keep.sum().item()) == 0:
        return out
    selected_receivers = receivers[keep]
    selected_neighbors = neighbors[keep]
    out.index_add_(0, selected_receivers, h[selected_neighbors])
    selected_degree = h.new_zeros(h.size(0), 1)
    selected_degree.index_add_(0, selected_receivers, h.new_ones(selected_receivers.numel(), 1))
    return out / selected_degree.clamp_min(1.0)


def build_model(
    model_name: str,
    in_feats: int,
    hidden: int,
    out_feats: int,
    dropout: float = 0.5,
) -> torch.nn.Module:
    if model_name == "GlobalViewMLP":
        return GlobalViewMLP(in_feats, hidden, out_feats, dropout=dropout)
    if model_name == "SelfN1MeanMLP":
        return NeighborAblationMLP(in_feats, hidden, out_feats, mode="mean", dropout=dropout)
    if model_name == "SelfSameNeighborMLP":
        return NeighborAblationMLP(in_feats, hidden, out_feats, mode="same", dropout=dropout)
    if model_name in {"GCN", "GAT", "GraphSAGE", "MLP"}:
        return PyGClassifier(model_name, in_feats, hidden, out_feats, dropout=dropout)
    raise ValueError(f"Unknown mainline model: {model_name}")


def _branch(in_dim: int, out_dim: int, dropout: float) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, out_dim),
        torch.nn.ReLU(),
        torch.nn.Dropout(dropout),
    )


def _classifier(in_dim: int, hidden: int, out_dim: int, dropout: float) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Linear(in_dim, hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden, out_dim),
    )


def _reset_linear_layers(module: torch.nn.Module) -> None:
    for layer in module.modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)


def _undirected_receivers_neighbors(edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    src, dst = edge_index.long()
    keep = src != dst
    src = src[keep]
    dst = dst[keep]
    return torch.cat([src, dst], dim=0), torch.cat([dst, src], dim=0)
