from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def compute_similarity_threshold(
    model,
    query_ds,
    index_ds,
    device: torch.device,
    percentile: float = 5.0,
) -> dict:
    """Threshold = percentile of best same-class cosine similarities on validation queries."""
    model.eval()
    index_embeddings, index_signs = [], []
    with torch.no_grad():
        for i in range(len(index_ds)):
            feat, mask, _ = index_ds[i]
            emb = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
            index_embeddings.append(emb)
            index_signs.append(index_ds.get_sign(i))
    index_embeddings = np.stack(index_embeddings)

    same_class_sims: list[float] = []
    with torch.no_grad():
        for i in range(len(query_ds)):
            feat, mask, _ = query_ds[i]
            query = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
            sims = index_embeddings @ query
            query_sign = query_ds.get_sign(i)
            same_mask = np.array([s == query_sign for s in index_signs])
            if not same_mask.any():
                continue
            same_class_sims.append(float(sims[same_mask].max()))

    if not same_class_sims:
        threshold = 0.5
    else:
        threshold = float(np.percentile(same_class_sims, percentile))

    return {
        "similarity_threshold": threshold,
        "percentile": percentile,
        "num_val_queries": len(query_ds),
        "num_same_class_pairs": len(same_class_sims),
        "same_class_sim_mean": float(np.mean(same_class_sims)) if same_class_sims else None,
        "same_class_sim_std": float(np.std(same_class_sims)) if same_class_sims else None,
    }


def save_threshold(run_dir: Path, threshold_info: dict) -> None:
    with open(run_dir / "similarity_threshold.json", "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, indent=2)


def load_threshold(run_dir: Path) -> dict | None:
    path = Path(run_dir) / "similarity_threshold.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_threshold(run_dir: Path, override: float | None = None) -> float:
    if override is not None:
        return override
    info = load_threshold(run_dir)
    if info is None:
        return 0.5
    return float(info["similarity_threshold"])


def save_confidence_threshold(run_dir: Path, threshold_info: dict) -> None:
    with open(Path(run_dir) / "confidence_threshold.json", "w", encoding="utf-8") as f:
        json.dump(threshold_info, f, indent=2)


def load_confidence_threshold(run_dir: Path) -> dict | None:
    path = Path(run_dir) / "confidence_threshold.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_confidence_threshold(run_dir: Path, override: float | None = None) -> float:
    if override is not None:
        return override
    info = load_confidence_threshold(run_dir)
    if info is None:
        # Conservative-ish default; callers can still override.
        return 0.9
    return float(info["confidence_threshold"])
