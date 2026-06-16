from __future__ import annotations

import numpy as np


def augment_points(
    points: np.ndarray,
    pen_up: np.ndarray,
    rotation_deg: float = 15.0,
    jitter_std: float = 0.01,
    scale_range: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply random rotation, scale, and jitter to xy coordinates."""
    if len(points) == 0:
        return points, pen_up
    rng = rng or np.random.default_rng()
    out = points.copy()
    angle = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    cx, cy = out[:, 0].mean(), out[:, 1].mean()
    x = out[:, 0] - cx
    y = out[:, 1] - cy
    xr = cos_a * x - sin_a * y
    yr = sin_a * x + cos_a * y
    scale = 1.0 + rng.uniform(-scale_range, scale_range)
    out[:, 0] = xr * scale + cx + rng.normal(0, jitter_std, len(out))
    out[:, 1] = yr * scale + cy + rng.normal(0, jitter_std, len(out))
    out[:, 0] = np.clip(out[:, 0], 0.0, 1.0)
    out[:, 1] = np.clip(out[:, 1], 0.0, 1.0)
    return out, pen_up.copy()
