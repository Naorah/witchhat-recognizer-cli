from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wha.data.loader import _as_strokes, count_points, count_strokes


def compute_dataset_stats(df: pd.DataFrame) -> dict:
    strokes = []
    points = []
    angles = []
    scales_x = []
    scales_y = []
    centers_x = []
    centers_y = []

    for _, row in df.iterrows():
        data = _as_strokes(row["data"])
        strokes.append(count_strokes(data))
        points.append(count_points(data))
        pose = row.get("pose") or {}
        if isinstance(pose, dict):
            if "angle" in pose:
                angles.append(float(pose["angle"]))
            if "scale_x" in pose:
                scales_x.append(float(pose["scale_x"]))
            if "scale_y" in pose:
                scales_y.append(float(pose["scale_y"]))
            if "center_x" in pose:
                centers_x.append(float(pose["center_x"]))
            if "center_y" in pose:
                centers_y.append(float(pose["center_y"]))

    class_counts = df["sign"].value_counts().to_dict()
    return {
        "total_samples": len(df),
        "num_classes": int(df["sign"].nunique()),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "avg_strokes": round(float(np.mean(strokes)), 3),
        "avg_points": round(float(np.mean(points)), 3),
        "median_strokes": float(np.median(strokes)),
        "median_points": float(np.median(points)),
        "pose": {
            "angle_mean": round(float(np.mean(angles)), 4) if angles else None,
            "angle_std": round(float(np.std(angles)), 4) if angles else None,
            "scale_x_mean": round(float(np.mean(scales_x)), 4) if scales_x else None,
            "scale_y_mean": round(float(np.mean(scales_y)), 4) if scales_y else None,
            "center_x_mean": round(float(np.mean(centers_x)), 4) if centers_x else None,
            "center_y_mean": round(float(np.mean(centers_y)), 4) if centers_y else None,
        },
    }


def save_stats_report(stats: dict, quality: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {"quality": quality, "stats": stats}
    with open(output_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Dataset Report",
        "",
        f"- Total samples: **{stats['total_samples']}**",
        f"- Classes: **{stats['num_classes']}**",
        f"- Avg strokes: **{stats['avg_strokes']}**",
        f"- Avg points: **{stats['avg_points']}**",
        "",
        "## Quality",
        "",
        f"- Duplicate ids: {quality['duplicate_ids']}",
        f"- Duplicate sample_ids: {quality['duplicate_sample_ids']}",
        f"- Empty samples: {quality['empty_samples']}",
        f"- Invalid samples: {quality['invalid_samples']}",
        f"- Class imbalance ratio: {quality['imbalance_ratio']}",
        "",
        "## Pose distribution",
        "",
    ]
    pose = stats.get("pose", {})
    for key, value in pose.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## Class counts (top 15)")
    lines.append("")
    sorted_classes = sorted(stats["class_counts"].items(), key=lambda x: x[1], reverse=True)
    for sign, count in sorted_classes[:15]:
        lines.append(f"- {sign}: {count}")

    with open(output_dir / "dataset_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
