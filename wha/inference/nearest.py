from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from wha.inference.sample_loader import load_sample
from wha.inference.rejector import load_rejector
from wha.inference.threshold import resolve_threshold
from wha.models.embedding import EmbeddingModel
from wha.preprocessing.pipeline import strokes_to_tensors
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_embeddings_index, load_torch_weights

NO_MATCH = "NO_MATCH"


@dataclass
class NeighborResult:
    sign: str
    score: float
    sample_id: str
    rejected: bool = False


def _build_embedding_model(config: dict, device: torch.device) -> EmbeddingModel:
    max_points = config["data"].get("max_points", 128)
    model = EmbeddingModel(
        d_model=config["model"].get("d_model", 128),
        nhead=config["model"].get("nhead", 4),
        num_layers=config["model"].get("num_layers", 3),
        dim_feedforward=config["model"].get("dim_feedforward", 256),
        dropout=config["model"].get("dropout", 0.1),
        embed_dim=config["model"].get("embed_dim", 256),
        max_len=max_points + 8,
        use_cls=config["model"].get("use_cls", True),
    ).to(device)
    return model


def nearest_neighbors(
    run_dir: Path,
    sample_path: Path,
    top_k: int = 5,
    allow_reject: bool = False,
    threshold: float | None = None,
) -> list[NeighborResult]:
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    device = resolve_device(config.get("device", "auto"))
    weights = load_torch_weights(run_dir, map_location=device)
    model = _build_embedding_model(config, device)
    model.load_state_dict(weights["model_state"])
    model.eval()

    embeddings, ids, signs = load_embeddings_index(run_dir)
    sample = load_sample(sample_path)
    max_points = config["data"].get("max_points", 128)
    use_pose = config["data"].get("use_pose", False)
    pose = sample.get("pose", {}) if use_pose else {}
    if not isinstance(pose, dict):
        pose = {}
    features, mask = strokes_to_tensors(
        sample["data"], pose, max_points, use_pose=use_pose, augment=False
    )
    feat = torch.from_numpy(features).unsqueeze(0)
    msk = torch.from_numpy(mask).unsqueeze(0)

    with torch.no_grad():
        query = model(feat.to(device), msk.to(device)).cpu().numpy()[0]
    sims = embeddings @ query
    top_idx = np.argsort(-sims)[:top_k]

    # Rejection policy:
    # - If allow_reject and no explicit override threshold provided:
    #   try a learned rejector first; else fallback to similarity_threshold.json.
    rejector = load_rejector(run_dir) if allow_reject and threshold is None else None
    sim_threshold = resolve_threshold(run_dir, threshold) if allow_reject and rejector is None else None

    results: list[NeighborResult] = []
    for idx in top_idx:
        score = float(sims[idx])
        rejected = False
        if allow_reject and rejector is not None:
            # Build simple features from top-k similarities for this query.
            # Here we approximate top2/mean_top5 from the sims array once.
            top5 = np.sort(sims)[-5:][::-1] if sims.size else np.zeros((5,), dtype=np.float32)
            top1 = float(top5[0]) if len(top5) else score
            top2 = float(top5[1]) if len(top5) > 1 else top1
            margin = top1 - top2
            mean_top5 = float(np.mean(top5)) if len(top5) else top1
            feats = np.asarray([[top1, top2, margin, mean_top5]], dtype=np.float32)
            p_acc = float(rejector.predict_accept_proba(feats)[0])
            rejected = p_acc < float(rejector.threshold)
        elif allow_reject and sim_threshold is not None:
            rejected = score < sim_threshold

        sign = NO_MATCH if rejected else str(signs[idx])
        results.append(NeighborResult(sign=sign, score=score, sample_id=str(ids[idx]), rejected=rejected))

    if allow_reject and results and results[0].rejected:
        return [NeighborResult(sign=NO_MATCH, score=results[0].score, sample_id="", rejected=True)]

    return results


def classify_by_embedding(
    run_dir: Path,
    sample_path: Path,
    allow_reject: bool = False,
    threshold: float | None = None,
) -> NeighborResult:
    """Classify via nearest neighbor on embeddings (top-1)."""
    neighbors = nearest_neighbors(
        run_dir, sample_path, top_k=1, allow_reject=allow_reject, threshold=threshold
    )
    return neighbors[0]
