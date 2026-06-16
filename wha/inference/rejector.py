from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from wha.inference.sample_loader import load_sample
from wha.models.embedding import EmbeddingModel
from wha.preprocessing.dataset import WhaDataset
from wha.preprocessing.pipeline import strokes_to_tensors
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_embeddings_index, load_torch_weights


@dataclass
class EmbeddingRejector:
    feature_names: list[str]
    coef: list[float]
    intercept: float
    threshold: float

    def predict_accept_proba(self, feats: np.ndarray) -> np.ndarray:
        w = np.asarray(self.coef, dtype=np.float32)[None, :]
        b = float(self.intercept)
        z = feats.astype(np.float32) @ w.T + b
        return 1.0 / (1.0 + np.exp(-z[:, 0]))


def rejector_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "embedding_rejector.json"


def save_rejector(run_dir: str | Path, info: dict) -> None:
    run_dir = Path(run_dir)
    with open(rejector_path(run_dir), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_rejector(run_dir: str | Path) -> EmbeddingRejector | None:
    path = rejector_path(run_dir)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return EmbeddingRejector(
        feature_names=list(data["feature_names"]),
        coef=[float(x) for x in data["coef"]],
        intercept=float(data["intercept"]),
        threshold=float(data["threshold"]),
    )


def _build_embedding_model(config: dict, device: torch.device) -> EmbeddingModel:
    max_points = config["data"].get("max_points", 128)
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


def _topk_sims(index_embeddings: np.ndarray, query_emb: np.ndarray, k: int = 5) -> np.ndarray:
    sims = index_embeddings @ query_emb
    if sims.size == 0:
        return np.zeros((k,), dtype=np.float32)
    k = min(k, sims.size)
    # partial sort then full sort of top-k
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    top = np.sort(sims[idx])[::-1]
    if len(top) < k:
        top = np.pad(top, (0, k - len(top)), constant_values=float(top[-1]) if len(top) else 0.0)
    return top.astype(np.float32)


def _features_from_topk(topk: np.ndarray) -> np.ndarray:
    top1 = float(topk[0]) if len(topk) > 0 else 0.0
    top2 = float(topk[1]) if len(topk) > 1 else top1
    margin = top1 - top2
    mean_top5 = float(np.mean(topk[:5])) if len(topk) >= 1 else 0.0
    return np.asarray([top1, top2, margin, mean_top5], dtype=np.float32)


def _embed_from_sample_dict(
    sample: dict,
    model: EmbeddingModel,
    device: torch.device,
    max_points: int,
    use_pose: bool,
) -> np.ndarray:
    pose = sample.get("pose", {}) if use_pose else {}
    if not isinstance(pose, dict):
        pose = {}
    features, mask = strokes_to_tensors(sample["data"], pose, max_points, use_pose=use_pose, augment=False)
    feat_t = torch.from_numpy(features).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model(feat_t, mask_t).cpu().numpy()[0]
    return emb.astype(np.float32)


def calibrate_embedding_rejector(
    run_dir: str | Path,
    rejected_parquet: str | Path,
    split: str = "val",
    min_coverage: float = 0.85,
    max_id_samples: int | None = None,
    max_ood_samples: int | None = None,
    topk: int = 5,
) -> dict:
    """
    Fit a logistic rejector on embedding similarity statistics.

    - ID positives: samples from the chosen split (default: val)
    - OOD negatives: rows from rejected_parquet
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    if str(config["model"]["type"]) != "embedding":
        raise ValueError("Rejector calibration requires an embedding run.")

    device = resolve_device(config.get("device", "auto"))
    weights = load_torch_weights(run_dir, map_location=device)
    model = _build_embedding_model(config, device)
    model.load_state_dict(weights["model_state"])
    model.eval()

    index_embeddings, _, _ = load_embeddings_index(run_dir)
    index_embeddings = index_embeddings.astype(np.float32)

    data_cfg = config.get("data", {})
    splits_dir = data_cfg.get("splits_dir", "datasets/splits")
    max_points = int(data_cfg.get("max_points", 128))
    use_pose = bool(data_cfg.get("use_pose", False))

    # ID set
    ds = WhaDataset(split, splits_dir, max_points, use_pose, flat=False)
    n_id = len(ds) if max_id_samples is None else min(len(ds), int(max_id_samples))
    X_id = np.zeros((n_id, 4), dtype=np.float32)
    with torch.no_grad():
        for i in range(n_id):
            feat, mask, _ = ds[i]
            q = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
            top = _topk_sims(index_embeddings, q.astype(np.float32), k=topk)
            X_id[i] = _features_from_topk(top)

    # OOD set (rejected parquet)
    import pandas as pd

    ood_df = pd.read_parquet(Path(rejected_parquet))
    if max_ood_samples is not None:
        ood_df = ood_df.head(int(max_ood_samples)).reset_index(drop=True)
    n_ood = len(ood_df)
    X_ood = np.zeros((n_ood, 4), dtype=np.float32)
    for j, (_, row) in enumerate(ood_df.iterrows()):
        emb = _embed_from_sample_dict(row.to_dict(), model, device, max_points, use_pose)
        top = _topk_sims(index_embeddings, emb, k=topk)
        X_ood[j] = _features_from_topk(top)

    X = np.concatenate([X_id, X_ood], axis=0)
    y = np.concatenate([np.ones((n_id,), dtype=np.int64), np.zeros((n_ood,), dtype=np.int64)], axis=0)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)

    # Choose threshold on ID set: minimize OOD FAR under coverage constraint on ID.
    proba_id = clf.predict_proba(X_id)[:, 1].astype(np.float32)
    proba_ood = clf.predict_proba(X_ood)[:, 1].astype(np.float32) if n_ood else np.zeros((0,), dtype=np.float32)

    qs = np.linspace(0.0, 1.0, 201)
    candidates = np.quantile(proba_id, qs).astype(np.float32)
    best = None
    for thr in candidates:
        cov = float((proba_id >= thr).mean())
        if cov < min_coverage:
            continue
        ood_far = float((proba_ood >= thr).mean()) if len(proba_ood) else 0.0
        if best is None or ood_far < best["ood_false_accept_rate"] - 1e-12:
            best = {"threshold": float(thr), "coverage": cov, "ood_false_accept_rate": ood_far}
    if best is None:
        best = {
            "threshold": float(np.min(proba_id)),
            "coverage": float((proba_id >= np.min(proba_id)).mean()),
            "ood_false_accept_rate": float((proba_ood >= np.min(proba_id)).mean()) if len(proba_ood) else 0.0,
            "warning": "No threshold met min_coverage; fallback used.",
        }

    info = {
        "feature_names": ["top1", "top2", "margin", "mean_top5"],
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "threshold": float(best["threshold"]),
        "min_coverage": float(min_coverage),
        "split": split,
        "counts": {"id": int(n_id), "ood": int(n_ood)},
        "calibration": {
            "coverage_id_at_threshold": float(best["coverage"]),
            "ood_false_accept_rate_at_threshold": float(best["ood_false_accept_rate"]),
        },
    }
    save_rejector(run_dir, info)
    return info

