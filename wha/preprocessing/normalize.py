from __future__ import annotations

import math

import numpy as np


def normalize_bbox(points: np.ndarray) -> np.ndarray:
    """Center and scale points to unit bounding box."""
    if len(points) == 0:
        return points
    xy = points[:, :2].copy()
    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)
    center = (min_xy + max_xy) / 2.0
    scale = max((max_xy - min_xy).max(), 1e-6)
    xy = (xy - center) / scale
    out = points.copy()
    out[:, :2] = xy
    return out


def apply_pose_inverse(points: np.ndarray, pose: dict) -> np.ndarray:
    """Align drawing using inverse of reference pose transform."""
    if len(points) == 0 or not pose:
        return points

    xy = points[:, :2].copy()
    cx = float(pose.get("center_x", 0.5))
    cy = float(pose.get("center_y", 0.5))
    sx = max(float(pose.get("scale_x", 1.0)), 1e-6)
    sy = max(float(pose.get("scale_y", 1.0)), 1e-6)
    angle = float(pose.get("angle", 0.0))
    cos_a = float(pose.get("angle_cos", math.cos(angle)))
    sin_a = float(pose.get("angle_sin", math.sin(angle)))

    xy[:, 0] = (xy[:, 0] - cx) / sx
    xy[:, 1] = (xy[:, 1] - cy) / sy

    x = xy[:, 0].copy()
    y = xy[:, 1].copy()
    xy[:, 0] = cos_a * x + sin_a * y
    xy[:, 1] = -sin_a * x + cos_a * y

    out = points.copy()
    out[:, :2] = xy
    return out


def normalize_points(points: np.ndarray, pose: dict | None = None, use_pose: bool = False) -> np.ndarray:
    if use_pose and pose:
        points = apply_pose_inverse(points, pose)
    return normalize_bbox(points)
