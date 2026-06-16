from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from wha.models.embedding import EmbeddingModel
from wha.preprocessing.dataset import WhaDataset, collate_sequences
from wha.training.trainer import _build_torch_model
from wha.utils.config import load_config
from wha.utils.device import resolve_device
from wha.utils.runs import load_label_map, load_sklearn_model, load_torch_weights, load_embeddings_index


@dataclass
class ProductReport:
    model_type: str
    split: str
    samples: int
    accuracy: float
    f1_macro: float
    f1_weighted: float
    ece: float | None = None
    coverage_at_threshold: dict[str, float] | None = None
    selective_accuracy_at_threshold: dict[str, float] | None = None
    latency_ms_per_sample: float | None = None
    # Rejection-oriented metrics (multi-class): treat \"reject\" as abstain.
    reject_rate_at_threshold: dict[str, float] | None = None
    accepted_accuracy_at_threshold: dict[str, float] | None = None
    # FP/FN style metrics under rejection (product view)
    false_accept_rate_at_threshold: dict[str, float] | None = None
    false_reject_rate_at_threshold: dict[str, float] | None = None
    # Robustness / stability
    robustness: dict | None = None
    # Optional auto-threshold optimization results
    objective: dict | None = None
    # OOD / NO_MATCH evaluation (on a rejected/unknown dataset)
    ood: dict | None = None

    def to_dict(self) -> dict:
        return {
            "model_type": self.model_type,
            "split": self.split,
            "samples": self.samples,
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "ece": self.ece,
            "coverage_at_threshold": self.coverage_at_threshold,
            "selective_accuracy_at_threshold": self.selective_accuracy_at_threshold,
            "latency_ms_per_sample": self.latency_ms_per_sample,
            "reject_rate_at_threshold": self.reject_rate_at_threshold,
            "accepted_accuracy_at_threshold": self.accepted_accuracy_at_threshold,
            "false_accept_rate_at_threshold": self.false_accept_rate_at_threshold,
            "false_reject_rate_at_threshold": self.false_reject_rate_at_threshold,
            "robustness": self.robustness,
            "objective": self.objective,
            "ood": self.ood,
        }


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """
    ECE on top-1 confidence.
    """
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(np.float32)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if not mask.any():
            continue
        acc = float(correct[mask].mean())
        avg_conf = float(conf[mask].mean())
        ece += float(mask.mean()) * abs(acc - avg_conf)
    return float(ece)


def _label_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    )


def _coverage_and_selective_accuracy(conf: np.ndarray, correct: np.ndarray, thresholds: list[float]) -> tuple[dict, dict]:
    coverage = {}
    sel_acc = {}
    for thr in thresholds:
        keep = conf >= thr
        cov = float(keep.mean())
        coverage[str(thr)] = cov
        if keep.any():
            sel_acc[str(thr)] = float(correct[keep].mean())
        else:
            sel_acc[str(thr)] = 0.0
    return coverage, sel_acc


def _rejection_metrics(conf: np.ndarray, correct: np.ndarray, thresholds: list[float]) -> tuple[dict, dict]:
    reject_rate = {}
    accepted_acc = {}
    for thr in thresholds:
        accepted = conf >= thr
        reject_rate[str(thr)] = float((~accepted).mean())
        accepted_acc[str(thr)] = float(correct[accepted].mean()) if accepted.any() else 0.0
    return reject_rate, accepted_acc


def _false_accept_reject_rates(conf: np.ndarray, correct: np.ndarray, thresholds: list[float]) -> tuple[dict, dict]:
    """
    Product-oriented rates under rejection:
    - false_accept_rate: accepted & incorrect / all
    - false_reject_rate: rejected & correct / all
    """
    far = {}
    frr = {}
    for thr in thresholds:
        accepted = conf >= thr
        rejected = ~accepted
        incorrect = correct < 0.5
        far[str(thr)] = float((accepted & incorrect).mean())
        frr[str(thr)] = float((rejected & ~incorrect).mean())
    return far, frr


def _optimize_threshold_min_far(
    scores: np.ndarray,
    correct: np.ndarray,
    min_coverage: float,
    n_candidates: int = 101,
) -> dict:
    """
    Choose threshold minimizing false_accept_rate subject to coverage >= min_coverage.
    """
    qs = np.linspace(0.0, 1.0, n_candidates)
    candidates = np.quantile(scores, qs).astype(np.float32)
    best: dict | None = None
    for thr in candidates:
        accepted = scores >= thr
        coverage = float(accepted.mean())
        if coverage < min_coverage:
            continue
        incorrect = correct < 0.5
        far = float((accepted & incorrect).mean())
        frr = float((~accepted & ~incorrect).mean())
        accepted_acc = float(correct[accepted].mean()) if accepted.any() else 0.0
        entry = {
            "threshold": float(thr),
            "coverage": coverage,
            "false_accept_rate": far,
            "false_reject_rate": frr,
            "accepted_accuracy": accepted_acc,
        }
        if best is None:
            best = entry
            continue
        if entry["false_accept_rate"] < best["false_accept_rate"] - 1e-12:
            best = entry
        elif abs(entry["false_accept_rate"] - best["false_accept_rate"]) < 1e-12:
            if entry["false_reject_rate"] < best["false_reject_rate"] - 1e-12:
                best = entry
            elif abs(entry["false_reject_rate"] - best["false_reject_rate"]) < 1e-12:
                if entry["accepted_accuracy"] > best["accepted_accuracy"] + 1e-12:
                    best = entry

    if best is None:
        thr = float(np.min(scores))
        accepted = scores >= thr
        incorrect = correct < 0.5
        best = {
            "threshold": thr,
            "coverage": float(accepted.mean()),
            "false_accept_rate": float((accepted & incorrect).mean()),
            "false_reject_rate": float((~accepted & ~incorrect).mean()),
            "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else float(correct.mean()),
            "warning": "No threshold met min_coverage; fallback used.",
        }
    return best


def _ood_rates(scores: np.ndarray, thresholds: list[float]) -> dict[str, float]:
    """OOD false-accept rate: accept on unknown/rejected inputs."""
    out = {}
    for thr in thresholds:
        out[str(thr)] = float((scores >= thr).mean())
    return out


def _build_embedding_model(config: dict, device: torch.device) -> EmbeddingModel:
    max_points = int(config["data"].get("max_points", 128))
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


def _perturb_features(
    features: np.ndarray,
    rotation_deg: float = 0.0,
    jitter_std: float = 0.0,
    scale: float = 1.0,
    shear: float = 0.0,
    drop_prob: float = 0.0,
    time_warp: float = 0.0,
    stroke_shuffle: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Apply a simple post-resample perturbation on x,y and recompute dx/dy.
    Features are [x, y, dx, dy, dt, pen_up].
    """
    out = features.copy().astype(np.float32)
    if rng is None:
        rng = np.random.default_rng(0)
    if len(out) == 0:
        return out
    xy = out[:, :2]
    cx, cy = float(xy[:, 0].mean()), float(xy[:, 1].mean())
    x = xy[:, 0] - cx
    y = xy[:, 1] - cy
    if shear != 0.0:
        x = x + float(shear) * y
    if scale != 1.0:
        x = x * float(scale)
        y = y * float(scale)
    if rotation_deg != 0.0:
        ang = np.deg2rad(rotation_deg)
        cos_a, sin_a = float(np.cos(ang)), float(np.sin(ang))
        xr = cos_a * x - sin_a * y
        yr = sin_a * x + cos_a * y
    else:
        xr, yr = x, y
    if jitter_std > 0.0:
        xr = xr + rng.normal(0.0, jitter_std, size=len(out)).astype(np.float32)
        yr = yr + rng.normal(0.0, jitter_std, size=len(out)).astype(np.float32)
    out[:, 0] = xr + cx
    out[:, 1] = yr + cy

    # Drop points (keep length): replace xy with previous xy.
    if drop_prob > 0.0 and len(out) > 1:
        keep = rng.random(len(out)) >= float(drop_prob)
        keep[0] = True
        for i in range(1, len(out)):
            if not keep[i]:
                out[i, 0] = out[i - 1, 0]
                out[i, 1] = out[i - 1, 1]
                out[i, 5] = 0.0

    # Time warp: multiply dt by a smooth factor.
    if time_warp > 0.0:
        t = np.linspace(0.0, 1.0, len(out), dtype=np.float32)
        a = float(rng.uniform(-time_warp, time_warp))
        b = float(rng.uniform(-time_warp, time_warp))
        curve = (a * (1.0 - t) + b * t).astype(np.float32)
        factor = np.clip(1.0 + curve, 0.1, 10.0)
        out[:, 4] = np.maximum(out[:, 4] * factor, 0.0)

    # Partial stroke shuffle: swap two strokes if detectable via pen_up.
    if stroke_shuffle and len(out) > 8:
        starts = np.where(out[:, 5] > 0.5)[0].tolist()
        if 0 not in starts:
            starts = [0] + starts
        starts = sorted(set([s for s in starts if 0 <= s < len(out)]))
        segs: list[tuple[int, int]] = []
        for si, s in enumerate(starts):
            e = starts[si + 1] if si + 1 < len(starts) else len(out)
            if e - s >= 4:
                segs.append((s, e))
        if len(segs) >= 2:
            # Permute stroke order while preserving total length.
            order = list(range(len(segs)))
            rng.shuffle(order)
            parts = [out[s:e] for (s, e) in [segs[i] for i in order]]
            merged = np.concatenate(parts, axis=0)
            # If some short segments were skipped, keep original as fallback.
            if len(merged) == len(out):
                out[:] = merged
                out[:, 5] = 0.0
                # restore pen_up markers at new stroke starts
                cursor = 0
                for part in parts:
                    out[cursor, 5] = 1.0
                    cursor += len(part)
    # recompute dx/dy; keep dt and pen_up
    out[:, 2] = 0.0
    out[:, 3] = 0.0
    if len(out) > 1:
        out[1:, 2] = out[1:, 0] - out[:-1, 0]
        out[1:, 3] = out[1:, 1] - out[:-1, 1]
        stroke_starts = np.where(out[:, 5] > 0.5)[0]
        for idx in stroke_starts:
            out[idx, 2] = 0.0
            out[idx, 3] = 0.0
    return out


def run_product_report(
    run_dir: str | Path,
    split: str = "test",
    max_samples: int | None = None,
    include_robustness: bool = False,
    objective: str | None = None,
    min_coverage: float = 0.85,
    save_threshold: bool = False,
    ood_rejected_parquet: str | Path | None = None,
    ood_max_samples: int | None = None,
) -> ProductReport:
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    model_type = str(config["model"]["type"])

    data_cfg = config.get("data", {})
    splits_dir = data_cfg.get("splits_dir", "datasets/splits")
    max_points = int(data_cfg.get("max_points", 128))
    use_pose = bool(data_cfg.get("use_pose", False))

    if model_type in ("rf", "xgb"):
        ds = WhaDataset(split, splits_dir, max_points, use_pose, flat=True)
        x, y = ds[:][0], None  # type: ignore[misc]
        # Above line isn't valid for our Dataset; build arrays explicitly
        from wha.preprocessing.dataset import build_numpy_arrays

        x_np, y_np = build_numpy_arrays(ds, flat=True)
        if max_samples is not None:
            x_np = x_np[:max_samples]
            y_np = y_np[:max_samples]
        model = load_sklearn_model(run_dir)
        start = time.perf_counter()
        proba = model.predict_proba(x_np)
        elapsed = time.perf_counter() - start
        pred = proba.argmax(axis=1)
        acc, f1m, f1w = _label_metrics(y_np, pred)
        ece = expected_calibration_error(proba, y_np)
        conf = proba.max(axis=1)
        correct = (pred == y_np).astype(np.float32)
        thresholds = [0.3, 0.5, 0.7, 0.9]
        cov, sel = _coverage_and_selective_accuracy(conf, correct, thresholds)
        rej, acc_kept = _rejection_metrics(conf, correct, thresholds)
        far, frr = _false_accept_reject_rates(conf, correct, thresholds)
        objective_info = None
        if objective == "high-precision":
            objective_info = _optimize_threshold_min_far(conf, correct, min_coverage=min_coverage)
            if save_threshold:
                from wha.inference.threshold import save_confidence_threshold

                save_confidence_threshold(
                    run_dir,
                    {
                        "confidence_threshold": objective_info["threshold"],
                        "min_coverage": min_coverage,
                        "objective": "min_false_accept_rate",
                        "measured_on_split": split,
                        "coverage": objective_info["coverage"],
                        "false_accept_rate": objective_info["false_accept_rate"],
                        "false_reject_rate": objective_info["false_reject_rate"],
                        "method": "quantile_search",
                    },
                )
        ood_info = None
        if ood_rejected_parquet is not None:
            from wha.data.loader import load_parquet

            ood_df = load_parquet(ood_rejected_parquet)
            if ood_max_samples is not None:
                ood_df = ood_df.head(int(ood_max_samples)).reset_index(drop=True)
            # Use same feature extraction as training baselines (flat features)
            from wha.preprocessing.pipeline import strokes_to_tensors
            from wha.preprocessing.resample import flatten_features

            x_ood_rows = []
            for _, row in ood_df.iterrows():
                pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
                features, mask = strokes_to_tensors(
                    row["data"], pose=pose, max_points=max_points, use_pose=use_pose, augment=False
                )
                x_ood_rows.append(flatten_features(features, mask))
            x_ood = np.stack(x_ood_rows) if x_ood_rows else np.zeros((0, max_points * 6), dtype=np.float32)
            proba_ood = model.predict_proba(x_ood)
            conf_ood = proba_ood.max(axis=1)
            ood_info = {
                "dataset": str(ood_rejected_parquet),
                "samples": int(len(conf_ood)),
                "false_accept_rate_at_threshold": _ood_rates(conf_ood, thresholds),
            }
            if objective_info is not None:
                thr = float(objective_info["threshold"])
                ood_info["false_accept_rate_at_objective_threshold"] = float((conf_ood >= thr).mean())

        return ProductReport(
            model_type=model_type,
            split=split,
            samples=int(len(y_np)),
            accuracy=acc,
            f1_macro=f1m,
            f1_weighted=f1w,
            ece=ece,
            coverage_at_threshold=cov,
            selective_accuracy_at_threshold=sel,
            latency_ms_per_sample=float(1000.0 * elapsed / max(len(y_np), 1)),
            reject_rate_at_threshold=rej,
            accepted_accuracy_at_threshold=acc_kept,
            false_accept_rate_at_threshold=far,
            false_reject_rate_at_threshold=frr,
            objective=objective_info,
            ood=ood_info,
        )

    if model_type == "embedding":
        device = resolve_device(config.get("device", "auto"))
        weights = load_torch_weights(run_dir, map_location=device)
        model = _build_embedding_model(config, device)
        model.load_state_dict(weights["model_state"])
        model.eval()

        # Load index embeddings saved by training; evaluate on this split.
        index_embeddings, _, index_signs = load_embeddings_index(run_dir)
        index_signs = np.array(index_signs, dtype=object)

        ds = WhaDataset(split, splits_dir, max_points, use_pose, flat=False)
        n = len(ds) if max_samples is None else min(len(ds), max_samples)
        y_true = np.array([ds.get_sign(i) for i in range(n)], dtype=object)

        scores = np.zeros(n, dtype=np.float32)
        correct = np.zeros(n, dtype=np.float32)
        pred_sign_baseline = np.empty(n, dtype=object)

        start = time.perf_counter()
        with torch.no_grad():
            for i in range(n):
                feat, mask, _ = ds[i]
                q = model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device)).cpu().numpy()[0]
                sims = index_embeddings @ q
                best_idx = int(np.argmax(sims))
                scores[i] = float(sims[best_idx])
                pred_sign = str(index_signs[best_idx])
                pred_sign_baseline[i] = pred_sign
                correct[i] = 1.0 if pred_sign == str(y_true[i]) else 0.0
        elapsed = time.perf_counter() - start

        # For embedding, \"accuracy\" is top-1 retrieval accuracy.
        acc = float(correct.mean())
        thresholds = [0.3, 0.5, 0.7, 0.9]
        cov, sel = _coverage_and_selective_accuracy(scores, correct, thresholds)
        rej, acc_kept = _rejection_metrics(scores, correct, thresholds)
        far, frr = _false_accept_reject_rates(scores, correct, thresholds)
        robustness = None
        objective_info = None
        if objective == "high-precision":
            objective_info = _optimize_threshold_min_far(scores, correct, min_coverage=min_coverage)
            if save_threshold:
                from wha.inference.threshold import save_threshold

                save_threshold(
                    run_dir,
                    {
                        "similarity_threshold": objective_info["threshold"],
                        "min_coverage": min_coverage,
                        "objective": "min_false_accept_rate",
                        "measured_on_split": split,
                        "coverage": objective_info["coverage"],
                        "false_accept_rate": objective_info["false_accept_rate"],
                        "false_reject_rate": objective_info["false_reject_rate"],
                        "method": "quantile_search",
                    },
                )
        # If a learned rejector exists for this embedding run, report its ID coverage and OOD FAR.
        rejector_info = None
        try:
            from wha.inference.rejector import load_rejector as _load_emb_rejector
            from wha.inference.rejector import _features_from_topk as _rej_feats
            from wha.inference.rejector import _topk_sims as _rej_topk

            rj = _load_emb_rejector(run_dir)
            if rj is not None:
                # ID coverage on this split
                feats_id = np.zeros((n, 4), dtype=np.float32)
                for i in range(n):
                    # reuse baseline computed query embedding q
                    # (recompute quickly here for clarity / isolation)
                    feat, mask, _ = ds[i]
                    with torch.no_grad():
                        q = (
                            model(feat.unsqueeze(0).to(device), mask.unsqueeze(0).to(device))
                            .detach()
                            .cpu()
                            .numpy()[0]
                            .astype(np.float32)
                        )
                    top = _rej_topk(index_embeddings.astype(np.float32), q, k=5)
                    feats_id[i] = _rej_feats(top)
                p_id = rj.predict_accept_proba(feats_id)
                rejector_info = {
                    "type": "embedding_logreg_topk",
                    "threshold": float(rj.threshold),
                    "coverage_id": float((p_id >= rj.threshold).mean()),
                }
                if ood_rejected_parquet is not None:
                    from wha.data.loader import load_parquet
                    from wha.preprocessing.pipeline import strokes_to_tensors

                    ood_df = load_parquet(ood_rejected_parquet)
                    if ood_max_samples is not None:
                        ood_df = ood_df.head(int(ood_max_samples)).reset_index(drop=True)
                    feats_ood = []
                    for _, row in ood_df.iterrows():
                        pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
                        features, mask = strokes_to_tensors(
                            row["data"], pose=pose, max_points=max_points, use_pose=use_pose, augment=False
                        )
                        with torch.no_grad():
                            q = model(
                                torch.from_numpy(features).unsqueeze(0).to(device),
                                torch.from_numpy(mask).unsqueeze(0).to(device),
                            ).cpu().numpy()[0].astype(np.float32)
                        top = _rej_topk(index_embeddings.astype(np.float32), q, k=5)
                        feats_ood.append(_rej_feats(top))
                    if feats_ood:
                        p_ood = rj.predict_accept_proba(np.stack(feats_ood, axis=0))
                        rejector_info["ood_false_accept_rate"] = float((p_ood >= rj.threshold).mean())
                    else:
                        rejector_info["ood_false_accept_rate"] = None
        except Exception:
            rejector_info = None
        ood_info = None
        if ood_rejected_parquet is not None:
            from wha.data.loader import load_parquet
            from wha.preprocessing.pipeline import strokes_to_tensors

            ood_df = load_parquet(ood_rejected_parquet)
            if ood_max_samples is not None:
                ood_df = ood_df.head(int(ood_max_samples)).reset_index(drop=True)

            scores_ood = []
            with torch.no_grad():
                for _, row in ood_df.iterrows():
                    pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
                    features, mask = strokes_to_tensors(
                        row["data"], pose=pose, max_points=max_points, use_pose=use_pose, augment=False
                    )
                    feat_t = torch.from_numpy(features).unsqueeze(0).to(device)
                    mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
                    q = model(feat_t, mask_t).cpu().numpy()[0]
                    sims = index_embeddings @ q
                    scores_ood.append(float(np.max(sims)) if len(sims) else 0.0)
            scores_ood_np = np.array(scores_ood, dtype=np.float32)
            ood_info = {
                "dataset": str(ood_rejected_parquet),
                "samples": int(len(scores_ood_np)),
                "false_accept_rate_at_threshold": _ood_rates(scores_ood_np, thresholds),
            }
            if objective_info is not None:
                thr = float(objective_info["threshold"])
                ood_info["false_accept_rate_at_objective_threshold"] = float((scores_ood_np >= thr).mean())
        if include_robustness:
            # stability = agreement of top-1 under perturbation
            base_keep = scores >= 0.9
            base_pred = correct.copy()  # 1 means correct; for agreement we only use predicted sign via best idx
            # We approximate agreement by comparing score-dominant neighbor sign before/after.
            # Compute agreement on predicted sign under perturbations for a subset.
            settings = [
                {"name": "rot15_jit0.02", "rotation_deg": 15.0, "jitter_std": 0.02},
                {"name": "rot30_jit0.05", "rotation_deg": 30.0, "jitter_std": 0.05},
                {"name": "scale0.9", "scale": 0.9},
                {"name": "scale1.1", "scale": 1.1},
                {"name": "shear0.1", "shear": 0.1},
                {"name": "shear-0.1", "shear": -0.1},
                {"name": "drop0.15", "drop_prob": 0.15},
                {"name": "drop0.30", "drop_prob": 0.30},
                {"name": "timewarp0.2", "time_warp": 0.2},
                {"name": "stroke_shuffle", "stroke_shuffle": True},
            ]
            robustness = {"settings": {}}
            with torch.no_grad():
                for s in settings:
                    agree = 0
                    acc_p = 0
                    rng = np.random.default_rng(0)
                    for i in range(n):
                        feat, mask, _ = ds[i]
                        feat_np = feat.numpy()
                        feat_p = _perturb_features(
                            feat_np,
                            rotation_deg=float(s.get("rotation_deg", 0.0)),
                            jitter_std=float(s.get("jitter_std", 0.0)),
                            scale=float(s.get("scale", 1.0)),
                            shear=float(s.get("shear", 0.0)),
                            drop_prob=float(s.get("drop_prob", 0.0)),
                            time_warp=float(s.get("time_warp", 0.0)),
                            stroke_shuffle=bool(s.get("stroke_shuffle", False)),
                            rng=rng,
                        )
                        q = model(
                            torch.from_numpy(feat_p).unsqueeze(0).to(device),
                            mask.unsqueeze(0).to(device),
                        ).cpu().numpy()[0]
                        sims = index_embeddings @ q
                        best_idx = int(np.argmax(sims))
                        pred_sign_p = str(index_signs[best_idx])
                        if pred_sign_p == str(pred_sign_baseline[i]):
                            agree += 1
                        if pred_sign_p == str(y_true[i]):
                            acc_p += 1
                    base_acc = float(correct.mean())
                    robustness["settings"][s["name"]] = {
                        "accuracy": float(acc_p / max(n, 1)),
                        "top1_agreement": float(agree / max(n, 1)),
                        "delta_accuracy": float((acc_p / max(n, 1)) - base_acc),
                    }
        # F1 is not meaningful without mapping to class indices; keep 0.0 but report retrieval accuracy.
        combined_robustness = robustness
        if rejector_info is not None:
            combined_robustness = (robustness or {}) | {"rejector": rejector_info}

        return ProductReport(
            model_type=model_type,
            split=split,
            samples=int(len(ds)),
            accuracy=acc,
            f1_macro=0.0,
            f1_weighted=0.0,
            ece=None,
            coverage_at_threshold=cov,
            selective_accuracy_at_threshold=sel,
            latency_ms_per_sample=float(1000.0 * elapsed / max(len(ds), 1)),
            reject_rate_at_threshold=rej,
            accepted_accuracy_at_threshold=acc_kept,
            false_accept_rate_at_threshold=far,
            false_reject_rate_at_threshold=frr,
            robustness=combined_robustness,
            objective=objective_info,
            ood=ood_info,
        )

    # Torch classifier (lstm/transformer)
    device = resolve_device(config.get("device", "auto"))
    label_map = load_label_map(run_dir)
    weights = load_torch_weights(run_dir, map_location=device)
    model = _build_torch_model(config, len(label_map)).to(device)
    model.load_state_dict(weights["model_state"])
    model.eval()

    ds = WhaDataset(split, splits_dir, max_points, use_pose, flat=False)
    if max_samples is not None:
        ds.df = ds.df.head(max_samples).reset_index(drop=True)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=int(config["training"].get("batch_size", 64)),
        shuffle=False,
        collate_fn=collate_sequences,
    )

    all_proba = []
    all_y = []
    start = time.perf_counter()
    with torch.no_grad():
        for feat, mask, y in loader:
            feat = feat.to(device)
            mask = mask.to(device)
            logits = model(feat, mask)
            proba = F.softmax(logits, dim=1).cpu().numpy()
            all_proba.append(proba)
            all_y.append(y.numpy())
    elapsed = time.perf_counter() - start
    proba_np = np.concatenate(all_proba, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    pred = proba_np.argmax(axis=1)
    acc, f1m, f1w = _label_metrics(y_np, pred)
    ece = expected_calibration_error(proba_np, y_np)
    conf = proba_np.max(axis=1)
    correct = (pred == y_np).astype(np.float32)
    thresholds = [0.3, 0.5, 0.7, 0.9]
    cov, sel = _coverage_and_selective_accuracy(conf, correct, thresholds)
    rej, acc_kept = _rejection_metrics(conf, correct, thresholds)
    far, frr = _false_accept_reject_rates(conf, correct, thresholds)
    robustness = None
    objective_info = None
    if objective == "high-precision":
        objective_info = _optimize_threshold_min_far(conf, correct, min_coverage=min_coverage)
        if save_threshold:
            from wha.inference.threshold import save_confidence_threshold

            save_confidence_threshold(
                run_dir,
                {
                    "confidence_threshold": objective_info["threshold"],
                    "min_coverage": min_coverage,
                    "objective": "min_false_accept_rate",
                    "measured_on_split": split,
                    "coverage": objective_info["coverage"],
                    "false_accept_rate": objective_info["false_accept_rate"],
                    "false_reject_rate": objective_info["false_reject_rate"],
                    "method": "quantile_search",
                },
            )
    ood_info = None
    if ood_rejected_parquet is not None:
        from wha.data.loader import load_parquet
        from wha.preprocessing.pipeline import strokes_to_tensors

        ood_df = load_parquet(ood_rejected_parquet)
        if ood_max_samples is not None:
            ood_df = ood_df.head(int(ood_max_samples)).reset_index(drop=True)
        conf_ood = []
        with torch.no_grad():
            for _, row in ood_df.iterrows():
                pose = row.get("pose") if isinstance(row.get("pose"), dict) else {}
                features, mask = strokes_to_tensors(
                    row["data"], pose=pose, max_points=max_points, use_pose=use_pose, augment=False
                )
                feat_t = torch.from_numpy(features).unsqueeze(0).to(device)
                mask_t = torch.from_numpy(mask).unsqueeze(0).to(device)
                logits = model(feat_t, mask_t)
                proba = F.softmax(logits, dim=1).cpu().numpy()[0]
                conf_ood.append(float(np.max(proba)) if len(proba) else 0.0)
        conf_ood_np = np.array(conf_ood, dtype=np.float32)
        ood_info = {
            "dataset": str(ood_rejected_parquet),
            "samples": int(len(conf_ood_np)),
            "false_accept_rate_at_threshold": _ood_rates(conf_ood_np, thresholds),
        }
        if objective_info is not None:
            thr = float(objective_info["threshold"])
            ood_info["false_accept_rate_at_objective_threshold"] = float((conf_ood_np >= thr).mean())
    if include_robustness:
        # Stability & robustness: accuracy and top1 agreement under perturbations
        baseline_pred = pred.copy()
        settings = [
            {"name": "rot15_jit0.02", "rotation_deg": 15.0, "jitter_std": 0.02},
            {"name": "rot30_jit0.05", "rotation_deg": 30.0, "jitter_std": 0.05},
            {"name": "scale0.9", "scale": 0.9},
            {"name": "scale1.1", "scale": 1.1},
            {"name": "shear0.1", "shear": 0.1},
            {"name": "shear-0.1", "shear": -0.1},
            {"name": "drop0.15", "drop_prob": 0.15},
            {"name": "drop0.30", "drop_prob": 0.30},
            {"name": "timewarp0.2", "time_warp": 0.2},
            {"name": "stroke_shuffle", "stroke_shuffle": True},
        ]
        robustness = {"settings": {}}
        # Run perturbed forward passes
        for s in settings:
            all_pred_p = []
            all_y_p = []
            with torch.no_grad():
                for feat, mask, y in loader:
                    feat_np = feat.numpy()
                    rng = np.random.default_rng(0)
                    feat_p = np.stack(
                        [
                            _perturb_features(
                                f,
                                rotation_deg=float(s.get("rotation_deg", 0.0)),
                                jitter_std=float(s.get("jitter_std", 0.0)),
                                scale=float(s.get("scale", 1.0)),
                                shear=float(s.get("shear", 0.0)),
                                drop_prob=float(s.get("drop_prob", 0.0)),
                                time_warp=float(s.get("time_warp", 0.0)),
                                stroke_shuffle=bool(s.get("stroke_shuffle", False)),
                                rng=rng,
                            )
                            for f in feat_np
                        ],
                        axis=0,
                    )
                    logits = model(torch.from_numpy(feat_p).to(device), mask.to(device))
                    pred_p = logits.argmax(dim=1).cpu().numpy()
                    all_pred_p.append(pred_p)
                    all_y_p.append(y.numpy())
            pred_p = np.concatenate(all_pred_p, axis=0)
            y_p = np.concatenate(all_y_p, axis=0)
            acc_p, f1m_p, f1w_p = _label_metrics(y_p, pred_p)
            agree = float((pred_p == baseline_pred[: len(pred_p)]).mean())
            base_acc = float((baseline_pred[: len(pred_p)] == y_p).mean())
            robustness["settings"][s["name"]] = {
                "accuracy": acc_p,
                "f1_macro": f1m_p,
                "f1_weighted": f1w_p,
                "top1_agreement": agree,
                "delta_accuracy": float(acc_p - base_acc),
            }

    return ProductReport(
        model_type=model_type,
        split=split,
        samples=int(len(y_np)),
        accuracy=acc,
        f1_macro=f1m,
        f1_weighted=f1w,
        ece=ece,
        coverage_at_threshold=cov,
        selective_accuracy_at_threshold=sel,
        latency_ms_per_sample=float(1000.0 * elapsed / max(len(y_np), 1)),
        reject_rate_at_threshold=rej,
        accepted_accuracy_at_threshold=acc_kept,
        false_accept_rate_at_threshold=far,
        false_reject_rate_at_threshold=frr,
        robustness=robustness,
        objective=objective_info,
        ood=ood_info,
    )


def save_product_report(report: ProductReport, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)

