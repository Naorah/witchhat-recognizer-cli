from __future__ import annotations

import numpy as np


def compute_features(points: np.ndarray, pen_up: np.ndarray) -> np.ndarray:
    """Build [x, y, dx, dy, dt, pen_up] features."""
    n = len(points)
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)

    x = points[:, 0]
    y = points[:, 1]
    t = points[:, 2]
    dx = np.zeros(n, dtype=np.float32)
    dy = np.zeros(n, dtype=np.float32)
    dt = np.zeros(n, dtype=np.float32)
    if n > 1:
        dx[1:] = x[1:] - x[:-1]
        dy[1:] = y[1:] - y[:-1]
        dt[1:] = t[1:] - t[:-1]
        stroke_starts = np.where(pen_up > 0.5)[0]
        for idx in stroke_starts:
            dx[idx] = 0.0
            dy[idx] = 0.0
            dt[idx] = 0.0

    pen = (pen_up > 0.5).astype(np.float32)
    return np.stack([x, y, dx, dy, dt, pen], axis=1).astype(np.float32)


def resample_trajectory(
    points: np.ndarray, pen_up: np.ndarray, max_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample x,y,t along arc length; recompute binary pen_up; mask all valid."""
    out_pts = np.zeros((max_points, 3), dtype=np.float32)
    out_pen = np.zeros(max_points, dtype=np.float32)
    mask = np.zeros(max_points, dtype=np.float32)
    n = len(points)
    if n == 0:
        return out_pts, out_pen, mask
    if n == 1:
        out_pts[0] = points[0]
        out_pen[0] = 1.0 if pen_up[0] > 0.5 else 0.0
        mask[0] = 1.0
        return out_pts, out_pen, mask

    stroke_starts = set(int(i) for i in np.where(pen_up > 0.5)[0])
    seg_lens = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    cumlen = np.zeros(n, dtype=np.float32)
    cumlen[1:] = np.cumsum(seg_lens)
    total = float(cumlen[-1])

    if total < 1e-9:
        out_pts[:] = points[0]
        out_pen[0] = 1.0 if 0 in stroke_starts else 0.0
        mask[:] = 1.0
        return out_pts, out_pen, mask

    targets = np.linspace(0.0, total, max_points)
    for i, target in enumerate(targets):
        idx = int(np.searchsorted(cumlen, target, side="right") - 1)
        idx = min(max(idx, 0), n - 2)
        seg_len = max(float(seg_lens[idx]), 1e-9)
        alpha = float((target - cumlen[idx]) / seg_len)
        alpha = min(max(alpha, 0.0), 1.0)
        out_pts[i, 0] = (1 - alpha) * points[idx, 0] + alpha * points[idx + 1, 0]
        out_pts[i, 1] = (1 - alpha) * points[idx, 1] + alpha * points[idx + 1, 1]
        out_pts[i, 2] = (1 - alpha) * points[idx, 2] + alpha * points[idx + 1, 2]
        nearest = idx if alpha < 0.5 else idx + 1
        out_pen[i] = 1.0 if nearest in stroke_starts else 0.0
        mask[i] = 1.0

    return out_pts, out_pen, mask


def resample_features(features: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Legacy wrapper: resample x,y,t from feature rows then recompute derivatives."""
    if features.shape[0] == 0:
        out = np.zeros((max_points, 6), dtype=np.float32)
        return out, np.zeros(max_points, dtype=np.float32)
    points = features[:, :3]
    pen_up = features[:, 5]
    points, pen_up, mask = resample_trajectory(points, pen_up, max_points)
    return compute_features(points, pen_up), mask


def flatten_features(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (features * mask[:, None]).reshape(-1)
