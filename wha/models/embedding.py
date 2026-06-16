from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from wha.models.transformer import TransformerClassifier


class EmbeddingModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        embed_dim: int = 256,
        max_len: int = 256,
        use_cls: bool = True,
    ):
        super().__init__()
        self.backbone = TransformerClassifier(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_classes=d_model,
            max_len=max_len,
            use_cls=use_cls,
        )
        self.backbone.head = nn.Identity()
        self.projection = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = self.backbone.encode_features(x, mask)
        emb = self.projection(pooled)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.encode(x, mask)
