from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from wha.data.loader import _as_strokes
from wha.inference.sample_loader import load_sample
from wha.models.lstm import LSTMClassifier
from wha.models.transformer import TransformerClassifier
from wha.preprocessing.dataset import WhaDataset
from wha.preprocessing.pipeline import strokes_to_tensors
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_label_map, load_torch_weights


@dataclass
class ClassifierRejector:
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
    return Path(run_dir) / "classifier_rejector.json"


def save_rejector(run_dir: str | Path, info: dict) -> None:
    run_dir = Path(run_dir)
    with open(rejector_path(run_dir), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def load_rejector(run_dir: str | Path) -> ClassifierRejector | None:
    path = rejector_path(run_dir)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return ClassifierRejector(
        feature_names=list(data["feature_names"]),
        coef=[float(x) for x in data["coef"]],
        intercept=float(data["intercept"]),
        threshold=float(data["threshold"]),
    )


def _build_classifier(config: dict, num_classes: int, device: torch.device):
    model_type = str(config["model"]["type"])
    max_points = int(config["data"].get("max_points", 128))
    if model_type == "lstm":
        return LSTMClassifier(
            hidden_dim=config["model"].get("hidden_dim", 128),
            num_layers=config["model"].get("num_layers", 2),
            num_classes=num_classes,
            dropout=config["model"].get("dropout", 0.2),
        ).to(device)
    if model_type == "transformer":
        return TransformerClassifier(
            d_model=config["model"].get("d_model", 128),
            nhead=config["model"].get("nhead", 4),
            num_layers=config["model"].get("num_layers", 3),
            dim_feedforward=config["model"].get("dim_feedforward", 256),
            dropout=config["model"].get("dropout", 0.1),
            num_classes=num_classes,
            max_len=max_points + 8,
            use_cls=config["model"].get("use_cls", True),
        ).to(device)
    raise ValueError(f"Unsupported classifier model_type for rejector: {model_type}")


def _features_from_logits(logits: np.ndarray) -> np.ndarray:
    """
    Logits/energy based features (better for OOD):
    - max_logit
    - logit_margin (top1 - top2)
    - energy = logsumexp(logits)
    - entropy of softmax (still informative but secondary)
    """
    logits = np.asarray(logits, dtype=np.float32)
    if logits.size == 0:
        return np.zeros((4,), dtype=np.float32)
    top = np.sort(logits)[::-1]
    max_logit = float(top[0])
    top2 = float(top[1]) if len(top) > 1 else max_logit
    logit_margin = max_logit - top2
    # energy (log-sum-exp)
    m = float(np.max(logits))
    energy = float(m + np.log(np.sum(np.exp(logits - m))))
    # entropy of softmax (optional)
    p = np.exp(logits - energy).astype(np.float32)
    entropy = float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum())
    return np.asarray([max_logit, logit_margin, energy, entropy], dtype=np.float32)


def calibrate_classifier_rejector(
    run_dir: str | Path,
    rejected_parquet: str | Path,
    split: str = "val",
    min_coverage: float = 0.85,
    max_id_samples: int | None = None,
    max_ood_samples: int | None = None,
) -> dict:
    """
    Fit a logistic rejector on classifier logits/energy statistics.

    - ID positives: samples from split (default: val)
    - OOD negatives: rows from rejected_parquet
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    model_type = str(config["model"]["type"])
    if model_type not in ("lstm", "transformer"):
        raise ValueError("Classifier rejector calibration requires a torch classifier run (lstm/transformer).")

    label_map = load_label_map(run_dir)
    device = resolve_device(config.get("device", "auto"))
    weights = load_torch_weights(run_dir, map_location=device)
    model = _build_classifier(config, len(label_map), device)
    model.load_state_dict(weights["model_state"])
    model.eval()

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
            logits = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
            log_np = logits.cpu().numpy()[0]
            X_id[i] = _features_from_logits(log_np)

    # OOD set
    import pandas as pd

    ood_df = pd.read_parquet(Path(rejected_parquet))
    if max_ood_samples is not None:
        ood_df = ood_df.head(int(max_ood_samples)).reset_index(drop=True)
    n_ood = len(ood_df)
    X_ood = np.zeros((n_ood, 4), dtype=np.float32)
    with torch.no_grad():
        for j, (_, row) in enumerate(ood_df.iterrows()):
            pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
            features, mask = strokes_to_tensors(
                row["data"], pose=pose, max_points=max_points, use_pose=use_pose, augment=False
            )
            logits = model(
                torch.from_numpy(features).unsqueeze(0).to(device),
                torch.from_numpy(mask).unsqueeze(0).to(device),
            )
            log_np = logits.cpu().numpy()[0]
            X_ood[j] = _features_from_logits(log_np)

    X = np.concatenate([X_id, X_ood], axis=0)
    y = np.concatenate([np.ones((n_id,), dtype=np.int64), np.zeros((n_ood,), dtype=np.int64)], axis=0)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)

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
        "feature_names": ["max_logit", "logit_margin", "energy", "entropy"],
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

