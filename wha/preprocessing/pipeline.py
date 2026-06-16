from __future__ import annotations

import numpy as np

from wha.preprocessing.augment import augment_points
from wha.preprocessing.normalize import normalize_points
from wha.preprocessing.resample import compute_features, resample_trajectory
from wha.preprocessing.strokes import strokes_to_points


def strokes_to_tensors(
    data,
    pose: dict | None,
    max_points: int,
    use_pose: bool = False,
    augment: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    points, pen_up = strokes_to_points(data)
    if augment:
        points, pen_up = augment_points(points, pen_up, rng=rng)
    pose_dict = pose if isinstance(pose, dict) else {}
    points = normalize_points(points, pose=pose_dict, use_pose=use_pose)
    points, pen_up, mask = resample_trajectory(points, pen_up, max_points)
    features = compute_features(points, pen_up)
    return features, mask
