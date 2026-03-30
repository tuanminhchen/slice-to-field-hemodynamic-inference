#!/usr/bin/env python3
"""
GraphVelocityNet：纯 PyTorch message passing（无 PyG），利用 internal-face 邻接。
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn.functional as F
from torch import nn


class GraphConvLayer(nn.Module):
    """
    有向边 (src -> dst) 上从 src 取特征，聚合到 dst（sum 或 mean），再与 h_i 拼接过 MLP，可选残差。
    """

    def __init__(
        self,
        hidden_dim: int,
        aggregation: Literal["mean", "sum"] = "mean",
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.aggregation = aggregation
        self.residual = residual
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        h: (N, hidden_dim)
        edge_index: (2, E) long, row0=src, row1=dst
        """
        N, d = h.shape
        if edge_index.numel() == 0:
            return h

        src = edge_index[0].long()
        dst = edge_index[1].long()
        msg = h[src]

        agg = torch.zeros(N, d, device=h.device, dtype=h.dtype)
        agg.index_add_(0, dst, msg)

        if self.aggregation == "mean":
            deg = torch.zeros(N, device=h.device, dtype=h.dtype)
            deg.index_add_(0, dst, torch.ones(dst.shape[0], device=h.device, dtype=h.dtype))
            agg = agg / deg.clamp(min=1.0).unsqueeze(1)
        elif self.aggregation == "sum":
            pass
        else:
            raise ValueError(self.aggregation)

        out = self.mlp(torch.cat([h, agg], dim=-1))
        if self.residual:
            out = out + h
        return F.relu(out)


class GraphVelocityNet(nn.Module):
    """
    encoder 9->64，K 层图卷积，decoder 64->3。
    """

    def __init__(
        self,
        in_dim: int = 9,
        hidden_dim: int = 64,
        num_message_layers: int = 3,
        out_dim: int = 3,
        aggregation: Literal["mean", "sum"] = "mean",
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_message_layers = num_message_layers
        self.encoder = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GraphConvLayer(hidden_dim, aggregation=aggregation, residual=residual)
                for _ in range(num_message_layers)
            ]
        )
        self.out_dim = out_dim
        self.decoder = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        batch 仅保留接口兼容（当前 forward 不依赖子图 id；拼大图时已 offset 边）。
        """
        _ = batch
        h = F.relu(self.encoder(x))
        for layer in self.layers:
            h = layer(h, edge_index)
        return self.decoder(h)

    def config_dict(self) -> dict:
        lay0 = self.layers[0] if self.layers else None
        return {
            "in_dim": self.in_dim,
            "hidden_dim": self.hidden_dim,
            "num_message_layers": len(self.layers),
            "out_dim": self.out_dim,
            "aggregation": lay0.aggregation if lay0 else "mean",
            "residual": lay0.residual if lay0 else True,
        }
