from __future__ import annotations

import torch
import torch.nn.functional as F


def triplet_loss(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    return F.relu(
        F.pairwise_distance(anchor, positive) - F.pairwise_distance(anchor, negative) + margin
    ).mean()


def contrastive_loss(anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """Margin-based contrastive loss on L2-normalized embeddings (cosine distance)."""
    pos_dist = 1.0 - F.cosine_similarity(anchor, positive)
    neg_dist = 1.0 - F.cosine_similarity(anchor, negative)
    return F.relu(pos_dist - neg_dist + margin).mean()
