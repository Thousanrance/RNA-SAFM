"""PyG graph encoder for nucleotide micro-environments.

The default backbone is GINE, which is a good fit for molecular graphs because
it can consume node features, edge features, and distance information at the
same time. The module also exposes a graph embedding that can be reused as a
structure token for downstream RNA language-model conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, GINConv, GraphConv, global_max_pool, global_mean_pool


@dataclass
class NTGNNConfig:
    type: str = "gine"
    hidden_dim: int = 256
    num_layers: int = 4
    dropout: float = 0.1
    node_input_dim: int = 128
    entity_input_dim: int = 2
    edge_input_dim: int = 3
    pos_dim: int = 3
    edge_pos_dim: int = 3
    edge_dist_dim: int = 1
    use_pos: bool = True
    use_distance: bool = True
    graph_pooling: str = "mean_max"


class NTGraphModule(nn.Module):
    """Graph encoder that returns node and graph embeddings.

    Parameters are intentionally lightweight so the module can be used both as a
    reusable component and as the backbone of the self-supervised LightningModule.
    """

    def __init__(self, type: str = "gine", config: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        config_dict = dict(config or {})
        allowed_fields = {field.name for field in fields(NTGNNConfig)}
        filtered_config = {key: value for key, value in config_dict.items() if key in allowed_fields}
        cfg = NTGNNConfig(**filtered_config)
        if type:
            cfg.type = type.lower()

        self.type = cfg.type
        self.config = cfg
        self.hidden_dim = int(cfg.hidden_dim)
        self.node_input_dim = int(cfg.node_input_dim)
        self.entity_input_dim = int(cfg.entity_input_dim)
        self.edge_input_dim = int(cfg.edge_input_dim)
        self.pos_dim = int(cfg.pos_dim)
        self.edge_pos_dim = int(cfg.edge_pos_dim)
        self.edge_dist_dim = int(cfg.edge_dist_dim)
        self.graph_pooling = str(cfg.graph_pooling)
        self.use_pos = bool(cfg.use_pos)
        self.use_distance = bool(cfg.use_distance)

        self.node_encoder = nn.Sequential(
            nn.Linear(
                self.node_input_dim
                + self.entity_input_dim
                + (self.pos_dim if self.use_pos else 0),
                self.hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(self.edge_input_dim + (self.edge_pos_dim + self.edge_dist_dim if self.use_distance else 0), self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(int(cfg.num_layers)):
            self.convs.append(self._build_conv(self.type))
            self.norms.append(nn.LayerNorm(self.hidden_dim))

        self.dropout = nn.Dropout(float(cfg.dropout))
        self.graph_proj = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

    def _build_conv(self, backbone: str) -> nn.Module:
        if backbone == "gine":
            return GINEConv(
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                ),
                train_eps=True,
            )
        if backbone == "gin":
            return GINConv(
                nn.Sequential(
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                ),
                train_eps=True,
            )
        if backbone == "graphconv":
            return GraphConv(self.hidden_dim, self.hidden_dim)
        raise ValueError(f"Unsupported GNN type '{backbone}'. Use 'gine', 'gin', or 'graphconv'.")

    @staticmethod
    def _ensure_2d(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return x.unsqueeze(-1)
        return x

    def _one_hot(self, values: torch.Tensor, num_classes: int, field_name: str) -> torch.Tensor:
        flat = values.view(-1).long()
        if flat.numel() == 0:
            return torch.zeros((0, num_classes), device=values.device, dtype=torch.float32)
        if int(flat.min().item()) < 0 or int(flat.max().item()) >= num_classes:
            raise ValueError(
                f"{field_name} contains ids outside [0, {num_classes - 1}]"
            )
        return F.one_hot(flat, num_classes=num_classes).to(dtype=torch.float32)

    def _build_node_features(self, data: Data) -> torch.Tensor:
        if getattr(data, "x", None) is None:
            num_nodes = int(data.num_nodes)
            node_ids = torch.zeros((num_nodes,), dtype=torch.long, device=data.edge_index.device if getattr(data, "edge_index", None) is not None else None)
        else:
            node_ids = data.x.view(-1).long()

        x = self._one_hot(node_ids, self.node_input_dim, "data.x")

        entity_attr = getattr(data, "entity", None)
        if entity_attr is None:
            entity_ids = torch.zeros((x.shape[0],), dtype=torch.long, device=x.device)
        else:
            entity_ids = torch.as_tensor(entity_attr, device=x.device).view(-1).long()
            if entity_ids.numel() != x.shape[0]:
                raise ValueError(
                    f"data.entity length mismatch: got {entity_ids.numel()}, expected {x.shape[0]}"
                )
        x = torch.cat([x, self._one_hot(entity_ids, self.entity_input_dim, "data.entity")], dim=-1)

        if self.use_pos and getattr(data, "pos", None) is not None:
            pos = data.pos.float()
            if pos.ndim != 2 or pos.size(-1) != self.pos_dim:
                raise ValueError(f"data.pos must have shape [num_nodes, {self.pos_dim}], got {tuple(pos.shape)}")
            x = torch.cat([x, pos], dim=-1)
        elif self.use_pos:
            x = torch.cat([x, torch.zeros((x.shape[0], self.pos_dim), device=x.device, dtype=x.dtype)], dim=-1)
        return x

    def _build_edge_features(self, data: Data) -> torch.Tensor:
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is not None:
            edge_ids = edge_attr.view(-1).long()
        else:
            num_edges = int(data.edge_index.shape[1]) if getattr(data, "edge_index", None) is not None else 0
            edge_ids = torch.zeros((num_edges,), dtype=torch.long, device=data.x.device if getattr(data, "x", None) is not None else data.edge_index.device)

        pieces = [self._one_hot(edge_ids, self.edge_input_dim, "data.edge_attr")]

        if self.use_distance and getattr(data, "pos", None) is not None and getattr(data, "edge_index", None) is not None:
            src, dst = data.edge_index
            rel = data.pos[dst] - data.pos[src]
            if rel.ndim != 2 or rel.size(-1) != self.edge_pos_dim:
                raise ValueError(f"Relative edge position must have shape [num_edges, {self.edge_pos_dim}], got {tuple(rel.shape)}")
            pieces.append(rel.float())
            pieces.append(rel.norm(dim=-1, keepdim=True).float())
        elif self.use_distance:
            num_edges = int(data.edge_index.shape[1]) if getattr(data, "edge_index", None) is not None else 0
            device = edge_ids.device
            pieces.append(torch.zeros((num_edges, self.edge_pos_dim), device=device, dtype=torch.float32))
            pieces.append(torch.zeros((num_edges, self.edge_dist_dim), device=device, dtype=torch.float32))

        return torch.cat(pieces, dim=-1)

    def forward(self, data: Data) -> Dict[str, torch.Tensor]:
        if getattr(data, "edge_index", None) is None:
            raise KeyError("NTGraphModule expects 'edge_index' in PyG Data")

        x = self.node_encoder(self._build_node_features(data))
        edge_attr = self.edge_encoder(self._build_edge_features(data))

        for conv, norm in zip(self.convs, self.norms):
            if self.type == "graphconv":
                h = conv(x, data.edge_index)
            else:
                h = conv(x, data.edge_index, edge_attr)
            h = norm(h)
            x = x + self.dropout(F.silu(h))

        batch = getattr(data, "batch", None)
        if batch is None:
            graph_mean = x.mean(dim=0, keepdim=True)
            graph_max = x.max(dim=0, keepdim=True).values
        else:
            graph_mean = global_mean_pool(x, batch)
            graph_max = global_max_pool(x, batch)

        if self.graph_pooling == "mean":
            graph_emb = self.graph_proj(torch.cat([graph_mean, graph_mean], dim=-1))
        elif self.graph_pooling == "max":
            graph_emb = self.graph_proj(torch.cat([graph_max, graph_max], dim=-1))
        else:
            graph_emb = self.graph_proj(torch.cat([graph_mean, graph_max], dim=-1))

        return {
            "node_emb": x, # Node embeddings of shape [num_nodes, hidden_dim]
            "graph_emb": graph_emb, # Graph embedding of shape [num_graphs, hidden_dim]
            "edge_emb": edge_attr, # Edge embeddings of shape [num_edges, hidden_dim]
        }

    def encode(self, data: Data) -> torch.Tensor:
        return self.forward(data)["graph_emb"]

    def encode_nodes(self, data: Data) -> torch.Tensor:
        return self.forward(data)["node_emb"]

        
