from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from wha.data.loader import _as_strokes, load_parquet
from wha.preprocessing.augment import augment_points
from wha.preprocessing.strokes import strokes_to_points


def _safe_pose(value) -> dict | None:
    """Avoid writing empty-struct pose {} to parquet (pyarrow limitation)."""
    if not isinstance(value, dict):
        return None
    return value if len(value) > 0 else None


def _deform_stroke(points: np.ndarray, pen_up: np.ndarray, strength: float, rng: np.random.Generator):
    if len(points) < 3:
        return points
    out = points.copy()
    idx = rng.integers(1, len(points) - 1)
    out[idx, 0] += rng.normal(0, strength)
    out[idx, 1] += rng.normal(0, strength)
    out[:, 0] = np.clip(out[:, 0], 0.0, 1.0)
    out[:, 1] = np.clip(out[:, 1], 0.0, 1.0)
    return out


def generate_variant(
    strokes: list,
    sign: str,
    source_id: str,
    rng: np.random.Generator | None = None,
    rotation_deg: float = 25.0,
    stretch_range: float = 0.15,
    jitter_std: float = 0.015,
    deform_strength: float = 0.03,
) -> dict:
    """Generate a synthetic drawing variant from canonical strokes."""
    rng = rng or np.random.default_rng()
    points, pen_up = strokes_to_points(_as_strokes(strokes))
    if len(points) == 0:
        raise ValueError("Empty strokes")

    angle = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    cx, cy = points[:, 0].mean(), points[:, 1].mean()
    x = points[:, 0] - cx
    y = points[:, 1] - cy
    sx = 1.0 + rng.uniform(-stretch_range, stretch_range)
    sy = 1.0 + rng.uniform(-stretch_range, stretch_range)
    points[:, 0] = cos_a * x * sx + sin_a * y * sy + cx
    points[:, 1] = -sin_a * x * sx + cos_a * y * sy + cy
    points[:, 0] = np.clip(points[:, 0], 0.0, 1.0)
    points[:, 1] = np.clip(points[:, 1], 0.0, 1.0)

    points, pen_up = augment_points(
        points, pen_up, rotation_deg=5.0, jitter_std=jitter_std, scale_range=0.03, rng=rng
    )
    points = _deform_stroke(points, pen_up, deform_strength, rng)

    stroke_starts = np.where(pen_up > 0.5)[0]
    starts = [0] + list(stroke_starts)
    ends = list(stroke_starts) + [len(points)]
    out_strokes: list[list[dict[str, float]]] = []
    for s, e in zip(starts, ends):
        if s >= e:
            continue
        stroke = []
        for i in range(s, e):
            stroke.append({"x": float(points[i, 0]), "y": float(points[i, 1]), "t": float(points[i, 2])})
        if stroke:
            out_strokes.append(stroke)

    new_id = f"syn_{uuid.uuid4().hex[:10]}"
    return {
        "id": new_id,
        "sample_id": new_id,
        "sign": sign,
        "data": out_strokes,
        "pose": {},
        "source_id": source_id,
        "synthetic": True,
    }


def generate_synthetic_batch(
    input_path: str | Path,
    output_dir: str | Path,
    variants_per_sample: int = 3,
    seed: int = 42,
    max_samples: int | None = None,
) -> list[Path]:
    """Generate synthetic JSON samples from a parquet dataset."""
    df = load_parquet(input_path)
    if max_samples:
        n = min(max_samples, len(df))
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for _, row in df.iterrows():
        strokes = _as_strokes(row["data"])
        sign = str(row["sign"])
        source_id = str(row["id"])
        for _ in range(variants_per_sample):
            sample = generate_variant(strokes, sign, source_id, rng=rng)
            out_path = output_dir / f"{sample['id']}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(sample, f, indent=2)
            written.append(out_path)
    return written


def append_accepted_to_parquet(sample: dict, accepted_parquet_path: str | Path) -> None:
    """
    Append an accepted synthetic sample to a dedicated parquet.

    Important: we do NOT append to the base dataset.parquet directly.
    """
    accepted_parquet_path = Path(accepted_parquet_path)
    row = {
        "id": sample["id"],
        "sample_id": sample.get("sample_id", sample["id"]),
        "sign": sample["sign"],
        "data": sample["data"],
        "pose": _safe_pose(sample.get("pose")),
        "synthetic": True,
        "source_id": sample.get("source_id", ""),
    }
    new_df = pd.DataFrame([row])
    if accepted_parquet_path.exists() and accepted_parquet_path.stat().st_size > 0:
        try:
            df = pd.read_parquet(accepted_parquet_path)
            if "id" in df.columns and row["id"] in set(df["id"].astype(str).tolist()):
                return
            df = pd.concat([df, new_df], ignore_index=True)
        except Exception:
            # If parquet is corrupted/empty, start fresh.
            df = new_df
    else:
        df = new_df
    accepted_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(accepted_parquet_path, index=False)


def append_rejected_to_parquet(sample: dict, rejected_parquet_path: str | Path, reason: str | None = None) -> None:
    """
    Append a rejected synthetic proposal to a dedicated parquet.

    This parquet is NOT merged into the multi-class training dataset by default.
    It is used for product evaluation of rejection / OOD behavior.
    """
    rejected_parquet_path = Path(rejected_parquet_path)
    row = {
        "id": sample["id"],
        "sample_id": sample.get("sample_id", sample["id"]),
        # Keep intended sign label for analysis, but treat this dataset as "unknown" for training.
        "sign": sample.get("sign", "UNKNOWN"),
        "data": sample["data"],
        "pose": _safe_pose(sample.get("pose")),
        "synthetic": True,
        "source_id": sample.get("source_id", ""),
        "review_status": "rejected",
        "reject_reason": reason or "",
    }
    new_df = pd.DataFrame([row])
    if rejected_parquet_path.exists() and rejected_parquet_path.stat().st_size > 0:
        try:
            df = pd.read_parquet(rejected_parquet_path)
            if "id" in df.columns and row["id"] in set(df["id"].astype(str).tolist()):
                return
            df = pd.concat([df, new_df], ignore_index=True)
        except Exception:
            # If parquet is corrupted/empty, start fresh.
            df = new_df
    else:
        df = new_df
    rejected_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(rejected_parquet_path, index=False)


def merge_base_and_accepted(
    base_parquet_path: str | Path,
    accepted_parquet_path: str | Path,
    output_parquet_path: str | Path,
) -> None:
    """
    Merge base dataset with accepted synthetic samples into a new parquet.
    """
    base_parquet_path = Path(base_parquet_path)
    accepted_parquet_path = Path(accepted_parquet_path)
    output_parquet_path = Path(output_parquet_path)

    base_df = pd.read_parquet(base_parquet_path)
    if not accepted_parquet_path.exists():
        output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        base_df.to_parquet(output_parquet_path, index=False)
        return

    accepted_df = pd.read_parquet(accepted_parquet_path)
    # Keep only columns compatible with base schema; provenance stays in accepted parquet.
    keep_cols = [c for c in ["id", "sample_id", "sign", "data", "pose"] if c in accepted_df.columns]
    accepted_df = accepted_df[keep_cols]

    merged = pd.concat([base_df, accepted_df], ignore_index=True)
    merged = merged.drop_duplicates(subset=["id"], keep="first")
    output_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_parquet_path, index=False)
