from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wha.data.loader import _as_strokes
from wha.inference.sample_loader import load_sample
from wha.inference.rejector_classifier import load_rejector as load_classifier_rejector
from wha.models.lstm import LSTMClassifier
from wha.models.transformer import TransformerClassifier
from wha.preprocessing.pipeline import strokes_to_tensors
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_label_map, load_sklearn_model, load_torch_weights

NO_MATCH = "NO_MATCH"


def _topk_from_proba(proba: np.ndarray, label_map: dict[str, int], k: int) -> list[tuple[str, float]]:
    idx_to_sign = {v: name for name, v in label_map.items()}
    top = np.argsort(-proba)[:k]
    return [(idx_to_sign[int(i)], float(proba[i])) for i in top]


def recognize_sample(
    run_dir: Path,
    sample_path: Path,
    top_k: int = 3,
    allow_reject: bool = False,
    confidence_threshold: float | None = None,
) -> list[tuple[str, float]]:
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    label_map = load_label_map(run_dir)
    sample = load_sample(sample_path)
    data = _as_strokes(sample["data"])
    pose = sample.get("pose", {}) if isinstance(sample.get("pose"), dict) else {}

    data_cfg = config["data"]
    max_points = data_cfg.get("max_points", 128)
    use_pose = data_cfg.get("use_pose", False)
    features, mask = strokes_to_tensors(data, pose, max_points, use_pose=use_pose, augment=False)

    model_type = config["model"]["type"]
    if model_type in ("rf", "xgb"):
        model = load_sklearn_model(run_dir)
        flat = (features * mask[:, None]).reshape(1, -1)
        proba = model.predict_proba(flat)[0]
        predictions = _topk_from_proba(proba, label_map, top_k)
    else:
        device = resolve_device(config.get("device", "auto"))
        weights = load_torch_weights(run_dir, map_location=device)
        feat_t = torch.from_numpy(features).unsqueeze(0).to(device)
        mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)

        if model_type == "lstm":
            model = LSTMClassifier(
                hidden_dim=config["model"].get("hidden_dim", 128),
                num_layers=config["model"].get("num_layers", 2),
                num_classes=len(label_map),
                dropout=config["model"].get("dropout", 0.2),
            ).to(device)
        else:
            model = TransformerClassifier(
                d_model=config["model"].get("d_model", 128),
                nhead=config["model"].get("nhead", 4),
                num_layers=config["model"].get("num_layers", 3),
                dim_feedforward=config["model"].get("dim_feedforward", 256),
                dropout=config["model"].get("dropout", 0.1),
                num_classes=len(label_map),
                max_len=max_points + 8,
                use_cls=config["model"].get("use_cls", True),
            ).to(device)

        model.load_state_dict(weights["model_state"])
        model.eval()
        with torch.no_grad():
            logits = model(feat_t, mask_t)
            proba = F.softmax(logits, dim=1).cpu().numpy()[0]
        predictions = _topk_from_proba(proba, label_map, top_k)

    if allow_reject and confidence_threshold is None:
        # Prefer a learned rejector if present (for OOD / NO_MATCH), else fallback to confidence threshold.
        rj = load_classifier_rejector(run_dir)
        if rj is not None and model_type not in ("rf", "xgb"):
            # Prefer logits/energy-based rejector features.
            log_np = logits.detach().cpu().numpy()[0].astype(np.float32)
            top = np.sort(log_np)[::-1]
            max_logit = float(top[0]) if len(top) else 0.0
            top2 = float(top[1]) if len(top) > 1 else max_logit
            logit_margin = max_logit - top2
            m = float(np.max(log_np)) if len(log_np) else 0.0
            energy = float(m + np.log(np.sum(np.exp(log_np - m)))) if len(log_np) else 0.0
            p = np.exp(log_np - energy).astype(np.float32) if len(log_np) else np.zeros((0,), dtype=np.float32)
            entropy = float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum()) if len(p) else 0.0
            feats = np.asarray([[max_logit, logit_margin, energy, entropy]], dtype=np.float32)
            p_acc = float(rj.predict_accept_proba(feats)[0])
            if predictions and p_acc < float(rj.threshold):
                return [(NO_MATCH, predictions[0][1])]
        else:
            from wha.inference.threshold import resolve_confidence_threshold

            confidence_threshold = resolve_confidence_threshold(run_dir)

    if allow_reject and predictions and confidence_threshold is not None and predictions[0][1] < confidence_threshold:
        return [(NO_MATCH, predictions[0][1])]
    return predictions


def find_best_run(runs_dir: Path, model_types: set[str] | None = None) -> Path | None:
    from wha.utils.runs import list_runs, load_metrics

    best_run = None
    best_score = -1.0
    for run in list_runs(runs_dir):
        metrics = load_metrics(run)
        if model_types and metrics.get("model_type") not in model_types:
            continue
        test = metrics.get("test", {})
        score = test.get("f1_macro", test.get("accuracy", test.get("retrieval_top1_accuracy", -1)))
        if score is not None and score > best_score:
            best_score = float(score)
            best_run = run
    return best_run
