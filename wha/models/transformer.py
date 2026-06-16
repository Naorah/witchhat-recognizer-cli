from __future__ import annotations

import torch
import torch.nn as nn

from wha.models.lstm import PositionalEncoding


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 26,
        max_len: int = 256,
        use_cls: bool = True,
    ):
        super().__init__()
        self.use_cls = use_cls
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) if use_cls else None
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len + 1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, num_classes))

    def _encode(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(self.input_proj(x))
        if self.use_cls:
            batch = x.size(0)
            cls = self.cls_token.expand(batch, -1, -1)
            h = torch.cat([cls, h], dim=1)
            cls_mask = torch.ones(batch, 1, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([cls_mask, mask], dim=1)
        h = self.pos_enc(h)
        key_padding = mask == 0
        h = self.encoder(h, src_key_padding_mask=key_padding)
        if self.use_cls:
            return h[:, 0]
        weights = mask.unsqueeze(-1)
        return (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self._encode(x, mask))

    def encode_features(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self._encode(x, mask)
