from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = {"id", "sample_id", "sign", "data", "pose"}


@dataclass
class SampleRecord:
    id: str
    sample_id: str
    sign: str
    data: list[list[dict[str, float]]]
    pose: dict[str, float]


def load_parquet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def validate_sample(data, pose: dict | None) -> list[str]:
    issues: list[str] = []
    data = _as_strokes(data)
    if not data:
        issues.append("empty_strokes")
        return issues
    for si, stroke in enumerate(data):
        if not stroke:
            issues.append(f"empty_stroke_{si}")
            continue
        prev_t = None
        for pi, pt in enumerate(stroke):
            for key in ("t", "x", "y"):
                if key not in pt:
                    issues.append(f"missing_{key}_stroke_{si}_pt_{pi}")
            x, y = pt.get("x"), pt.get("y")
            if x is not None and not (0.0 <= x <= 1.0):
                issues.append(f"x_out_of_range_stroke_{si}_pt_{pi}")
            if y is not None and not (0.0 <= y <= 1.0):
                issues.append(f"y_out_of_range_stroke_{si}_pt_{pi}")
            t = pt.get("t")
            if t is not None and prev_t is not None and t < prev_t:
                issues.append(f"non_monotonic_t_stroke_{si}_pt_{pi}")
            if t is not None:
                prev_t = t
    if pose is not None and not isinstance(pose, dict):
        issues.append("invalid_pose_type")
    return issues


def _as_strokes(data) -> list:
    if data is None:
        return []
    if hasattr(data, "tolist"):
        data = data.tolist()
    return [stroke.tolist() if hasattr(stroke, "tolist") else list(stroke) for stroke in data]


def count_points(data) -> int:
    data = _as_strokes(data)
    return sum(len(stroke) for stroke in data)


def count_strokes(data) -> int:
    data = _as_strokes(data)
    return len(data)


def row_to_record(row: pd.Series) -> SampleRecord:
    return SampleRecord(
        id=str(row["id"]),
        sample_id=str(row["sample_id"]),
        sign=str(row["sign"]),
        data=row["data"],
        pose=row["pose"] if isinstance(row["pose"], dict) else {},
    )
