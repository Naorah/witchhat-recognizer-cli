from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from wha.inference.rejector import load_rejector as load_embedding_rejector
from wha.inference.recognize import NO_MATCH, recognize_sample
from wha.models.embedding import EmbeddingModel
from wha.preprocessing.pipeline import strokes_to_tensors
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_embeddings_index, load_torch_weights


@dataclass
class GateDecision:
    accepted: bool
    accept_proba: float | None
    threshold: float | None
    top1_sim: float
    top2_sim: float
    margin: float


def _build_embedding_model(config: dict, device: torch.device) -> EmbeddingModel:
    max_points = int(config["data"].get("max_points", 128))
    return EmbeddingModel(
        d_model=config["model"].get("d_model", 128),
        nhead=config["model"].get("nhead", 4),
        num_layers=config["model"].get("num_layers", 3),
        dim_feedforward=config["model"].get("dim_feedforward", 256),
        dropout=config["model"].get("dropout", 0.1),
        embed_dim=config["model"].get("embed_dim", 256),
        max_len=max_points + 8,
        use_cls=config["model"].get("use_cls", True),
    ).to(device)


def _topk_from_sims(sims: np.ndarray, k: int = 5) -> np.ndarray:
    if sims.size == 0:
        return np.zeros((k,), dtype=np.float32)
    k = min(k, sims.size)
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    top = np.sort(sims[idx])[::-1]
    if len(top) < k:
        top = np.pad(top, (0, k - len(top)), constant_values=float(top[-1]) if len(top) else 0.0)
    return top.astype(np.float32)


def gated_recognize_sample(
    embedding_run_dir: str | Path,
    classifier_run_dir: str | Path,
    sample_path: str | Path,
    top_k: int = 3,
    allow_reject: bool = True,
) -> tuple[list[tuple[str, float]], GateDecision]:
    """
    Gatekeeper policy:
    - If allow_reject and an embedding rejector exists: reject/accept based on rejector.
    - If accepted (or allow_reject is False): run classifier recognition and return top-k predictions.
    """
    embedding_run_dir = Path(embedding_run_dir)
    classifier_run_dir = Path(classifier_run_dir)
    sample_path = Path(sample_path)

    cfg = load_config(embedding_run_dir / "config.yaml")
    if str(cfg["model"]["type"]) != "embedding":
        raise ValueError("embedding_run_dir must point to an embedding run.")

    device = resolve_device(cfg.get("device", "auto"))
    weights = load_torch_weights(embedding_run_dir, map_location=device)
    emb_model = _build_embedding_model(cfg, device)
    emb_model.load_state_dict(weights["model_state"])
    emb_model.eval()

    index_embeddings, _, _ = load_embeddings_index(embedding_run_dir)
    index_embeddings = index_embeddings.astype(np.float32)

    max_points = int(cfg["data"].get("max_points", 128))
    use_pose = bool(cfg["data"].get("use_pose", False))

    from wha.inference.sample_loader import load_sample

    sample = load_sample(sample_path)
    pose = sample.get("pose", {}) if use_pose else {}
    if not isinstance(pose, dict):
        pose = {}
    features, mask = strokes_to_tensors(sample["data"], pose, max_points, use_pose=use_pose, augment=False)

    with torch.no_grad():
        q = emb_model(
            torch.from_numpy(features).unsqueeze(0).to(device),
            torch.from_numpy(mask).unsqueeze(0).to(device),
        ).cpu().numpy()[0].astype(np.float32)
    sims = index_embeddings @ q
    top5 = _topk_from_sims(sims, k=5)
    top1 = float(top5[0]) if len(top5) else 0.0
    top2 = float(top5[1]) if len(top5) > 1 else top1
    margin = float(top1 - top2)

    rj = load_embedding_rejector(embedding_run_dir) if allow_reject else None
    if allow_reject and rj is not None:
        mean_top5 = float(np.mean(top5)) if len(top5) else top1
        feats = np.asarray([[top1, top2, margin, mean_top5]], dtype=np.float32)
        p_acc = float(rj.predict_accept_proba(feats)[0])
        accepted = p_acc >= float(rj.threshold)
        decision = GateDecision(
            accepted=bool(accepted),
            accept_proba=p_acc,
            threshold=float(rj.threshold),
            top1_sim=top1,
            top2_sim=top2,
            margin=margin,
        )
        if not accepted:
            return [(NO_MATCH, top1)], decision
    else:
        decision = GateDecision(
            accepted=True,
            accept_proba=None,
            threshold=None,
            top1_sim=top1,
            top2_sim=top2,
            margin=margin,
        )

    preds = recognize_sample(classifier_run_dir, sample_path, top_k=top_k, allow_reject=False, confidence_threshold=None)
    return preds, decision

